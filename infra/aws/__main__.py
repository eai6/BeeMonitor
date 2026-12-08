"""
Pulumi IaC for BeeMonitor on AWS — Phase 2a (foundation).

Lays the bedrock that later phases build on:
  - the four S3 buckets created out-of-band in Phase 1a (imported here so
    Pulumi becomes the source of truth for their config);
  - the ECR repository the Django image will be pushed to;
  - the GitHub Actions OIDC role CI uses to push that image and (later)
    deploy infra changes;
  - an ECS task role + matching policy the Django app will run as in
    Phase 2b;
  - empty Secrets Manager entries for the secrets Django needs at runtime
    (values are filled out-of-band via `aws secretsmanager put-secret-value`
    so they never appear in source or state).

Compute resources (RDS, Fargate, ALB, ACM, Route53) come in Phase 2b. See
`memory/09_aws_migration_plan.md`.
"""

import json

import pulumi
import pulumi_aws as aws
import pulumi_random as random


# ---------------------------------------------------------------------------
# Config + identity
# ---------------------------------------------------------------------------

config = pulumi.Config()
env = config.get("environment") or "dev"
github_repo = config.require("github-repo")  # e.g. "owner/repo"
image_tag = config.get("image-tag") or "latest"
deploy_service = config.get_bool("deploy-service") or False
instance_cpu = config.get("instance-cpu") or "1024"   # 1 vCPU
instance_memory = config.get("instance-memory") or "4096"  # 4 GB: big batches (memory/82)
# Auto-analysis toggle. When false, the app gets an empty SAGEMAKER_ENDPOINT_NAME
# so Pi uploads do NOT spawn analysis jobs (useful while testing the pipeline).
_analysis_enabled = config.get_bool("analysis-enabled")
analysis_enabled = True if _analysis_enabled is None else _analysis_enabled

prefix = f"beemonitor-{env}"
account_id = aws.get_caller_identity().account_id
region = aws.get_region().name


# ---------------------------------------------------------------------------
# S3 buckets (imported from Phase 1a)
# ---------------------------------------------------------------------------
# The bucket *names* are already created in AWS (Phase 1a used `aws s3api
# create-bucket`). We import them so Pulumi manages their config — versioning,
# encryption, public-access-block, and the raw-videos lifecycle. The
# `aws s3 import` step is part of stack-init; see infra/aws/README before the
# first `pulumi up`.

def _bucket(logical: str, area: str) -> aws.s3.BucketV2:
    name = f"{prefix}-{area}-{account_id}"
    bucket = aws.s3.BucketV2(
        logical,
        bucket=name,
        # `force_destroy=False` is the default; spelled out so we can flip it
        # if we ever genuinely want to tear a bucket down.
        force_destroy=False,
        opts=pulumi.ResourceOptions(
            # Imported resources keep their existing AWS-side configuration on
            # the first run. Protect to stop accidental `pulumi destroy`.
            protect=True,
        ),
    )
    pab = aws.s3.BucketPublicAccessBlock(
        f"{logical}-pab",
        bucket=bucket.id,
        block_public_acls=True,
        block_public_policy=True,
        ignore_public_acls=True,
        restrict_public_buckets=True,
    )
    # Refuse plain-HTTP requests. Presigned URLs and the SDKs already use
    # HTTPS; this makes it a guarantee rather than a default.
    aws.s3.BucketPolicy(
        f"{logical}-tls-only",
        bucket=bucket.id,
        policy=bucket.arn.apply(lambda arn: json.dumps({
            "Version": "2012-10-17",
            "Statement": [{
                "Sid": "DenyInsecureTransport",
                "Effect": "Deny",
                "Principal": "*",
                "Action": "s3:*",
                "Resource": [arn, f"{arn}/*"],
                "Condition": {"Bool": {"aws:SecureTransport": "false"}},
            }],
        })),
        opts=pulumi.ResourceOptions(depends_on=[pab]),
    )
    aws.s3.BucketServerSideEncryptionConfigurationV2(
        f"{logical}-sse",
        bucket=bucket.id,
        rules=[aws.s3.BucketServerSideEncryptionConfigurationV2RuleArgs(
            apply_server_side_encryption_by_default=aws.s3
                .BucketServerSideEncryptionConfigurationV2RuleApplyServerSideEncryptionByDefaultArgs(
                    sse_algorithm="AES256",
                ),
            bucket_key_enabled=True,
        )],
    )
    aws.s3.BucketVersioningV2(
        f"{logical}-versioning",
        bucket=bucket.id,
        versioning_configuration=aws.s3.BucketVersioningV2VersioningConfigurationArgs(
            status="Enabled",
        ),
    )
    return bucket


raw_videos_bucket = _bucket("raw-videos", "raw-videos")
processed_bucket = _bucket("processed", "processed")
models_bucket = _bucket("models", "models")
user_configs_bucket = _bucket("user-configs", "user-configs")

# Browser direct-to-S3 uploads (apps/api/web_uploads) PUT straight from the web
# origin to raw-videos, so the bucket needs a CORS rule permitting the cross-origin
# preflight + PUT. Without it the browser reports "S3 PUT network error" (the PUT
# never gets a response). Presigned URL + IAM still enforce auth; CORS only tells
# the browser the cross-origin request is allowed.
_web_origins = [
    "https://beemonitor.edwardamoah.com",
    "https://mqnafc3ejc.us-east-1.awsapprunner.com",
]
aws.s3.BucketCorsConfigurationV2(
    "raw-videos-cors",
    bucket=raw_videos_bucket.id,
    cors_rules=[aws.s3.BucketCorsConfigurationV2CorsRuleArgs(
        allowed_methods=["PUT", "GET", "HEAD"],
        allowed_origins=_web_origins,
        allowed_headers=["*"],
        expose_headers=["ETag"],
        max_age_seconds=3000,
    )],
)

# Raw videos transition to cheaper tiers — these are large, infrequently
# accessed after initial analysis. Mirrors what we set with the CLI in 1a.
# At 90 days: Glacier INSTANT Retrieval, not Glacier Flexible. Flexible made
# clips unreadable without an hours-long restore — sampling, playback, analysis
# and auto-label all failed on 39% of the footage — to save ~$1.75/month on
# 197 GB. Instant Retrieval costs about the same to store and reads in
# milliseconds. See memory/38_sampling_on_sagemaker.md §4.7.
aws.s3.BucketLifecycleConfigurationV2(
    "raw-videos-lifecycle",
    bucket=raw_videos_bucket.id,
    rules=[aws.s3.BucketLifecycleConfigurationV2RuleArgs(
        id="raw-videos-tiering",
        status="Enabled",
        filter=aws.s3.BucketLifecycleConfigurationV2RuleFilterArgs(prefix=""),
        transitions=[
            aws.s3.BucketLifecycleConfigurationV2RuleTransitionArgs(
                days=30, storage_class="STANDARD_IA",
            ),
            aws.s3.BucketLifecycleConfigurationV2RuleTransitionArgs(
                days=90, storage_class="GLACIER_IR",
            ),
        ],
        noncurrent_version_expiration=aws.s3
            .BucketLifecycleConfigurationV2RuleNoncurrentVersionExpirationArgs(
                noncurrent_days=30,
            ),
    )],
)


# ---------------------------------------------------------------------------
# ECR — Django container image
# ---------------------------------------------------------------------------

ecr_repo = aws.ecr.Repository(
    "web-repo",
    name=f"{prefix}-web",
    image_tag_mutability="MUTABLE",  # CI re-pushes the `latest` tag on main
    image_scanning_configuration=aws.ecr.RepositoryImageScanningConfigurationArgs(
        scan_on_push=True,
    ),
    force_delete=False,
)

aws.ecr.LifecyclePolicy(
    "web-repo-lifecycle",
    repository=ecr_repo.name,
    policy=json.dumps({
        "rules": [{
            "rulePriority": 1,
            "description": "Expire untagged images after 14 days",
            "selection": {
                "tagStatus": "untagged",
                "countType": "sinceImagePushed",
                "countUnit": "days",
                "countNumber": 14,
            },
            "action": {"type": "expire"},
        }],
    }),
)


# ---------------------------------------------------------------------------
# IAM — GitHub Actions OIDC role
# ---------------------------------------------------------------------------
# The OIDC provider was already created for EcoMorph in this account; reference
# it by ARN instead of creating a duplicate (an account can only have one
# provider per issuer).

GH_PROVIDER = "token.actions.githubusercontent.com"
GH_PROVIDER_ARN = f"arn:aws:iam::{account_id}:oidc-provider/{GH_PROVIDER}"

# Trust scoped to main branch and version tags only — PRs and feature
# branches cannot assume this role.
gh_role = aws.iam.Role(
    "github-actions-role",
    name=f"{prefix}-github-actions",
    description="GitHub Actions OIDC role for BeeMonitor CI",
    assume_role_policy=json.dumps({
        "Version": "2012-10-17",
        "Statement": [{
            "Effect": "Allow",
            "Principal": {"Federated": GH_PROVIDER_ARN},
            "Action": "sts:AssumeRoleWithWebIdentity",
            "Condition": {
                "StringEquals": {f"{GH_PROVIDER}:aud": "sts.amazonaws.com"},
                "StringLike": {
                    f"{GH_PROVIDER}:sub": [
                        f"repo:{github_repo}:ref:refs/heads/main",
                        f"repo:{github_repo}:ref:refs/tags/v*",
                    ],
                },
            },
        }],
    }),
)

# Least-privilege: push to BOTH ECR repos that CI builds for —
# `beemonitor-{env}-web` (this stack) and `beemonitor-sm-{env}` (the
# SageMaker stack). The SageMaker ECR repo's ARN follows the same
# naming convention so we can reference it directly rather than via
# StackReference.
sm_ecr_repo_arn = (
    f"arn:aws:ecr:{region}:{account_id}:repository/beemonitor-sm-{env}"
)
# The fine-tuning trainer image (built by the build-push-training CI job).
sm_training_ecr_repo_arn = (
    f"arn:aws:ecr:{region}:{account_id}:repository/beemonitor-sm-{env}-training"
)
# The SAM 3 auto-labeler image (built by the build-push-sam3 CI job).
sm_sam3_ecr_repo_arn = (
    f"arn:aws:ecr:{region}:{account_id}:repository/beemonitor-sm-{env}-sam3"
)
ecr_push_policy_doc = ecr_repo.arn.apply(lambda repo_arn: json.dumps({
    "Version": "2012-10-17",
    "Statement": [
        {
            "Sid": "EcrLogin",
            "Effect": "Allow",
            "Action": ["ecr:GetAuthorizationToken"],
            "Resource": "*",
        },
        {
            "Sid": "EcrPushPullBeeMonitorRepos",
            "Effect": "Allow",
            "Action": [
                "ecr:BatchCheckLayerAvailability",
                "ecr:GetDownloadUrlForLayer",
                "ecr:BatchGetImage",
                "ecr:InitiateLayerUpload",
                "ecr:UploadLayerPart",
                "ecr:CompleteLayerUpload",
                "ecr:PutImage",
                "ecr:DescribeRepositories",
                "ecr:DescribeImages",
            ],
            "Resource": [repo_arn, sm_ecr_repo_arn, sm_training_ecr_repo_arn,
                         sm_sam3_ecr_repo_arn],
        },
    ],
}))

aws.iam.RolePolicy(
    "github-actions-ecr-push",
    role=gh_role.id,
    name="ecr-push",
    policy=ecr_push_policy_doc,
)

# CI also publishes the hardware-only edge update artifacts (feature 18) to the
# edge/ prefix of the models bucket. Scoped to that prefix ONLY — CI can't touch
# raw videos, model weights, the golden image, or anything else in the bucket.
edge_publish_policy_doc = models_bucket.arn.apply(lambda b: json.dumps({
    "Version": "2012-10-17",
    "Statement": [{
        "Sid": "EdgeArtifactPublish",
        "Effect": "Allow",
        "Action": ["s3:PutObject", "s3:GetObject"],
        "Resource": f"{b}/edge/*",
    }],
}))
aws.iam.RolePolicy(
    "github-actions-edge-publish",
    role=gh_role.id,
    name="edge-publish",
    policy=edge_publish_policy_doc,
)


# ---------------------------------------------------------------------------
# IAM — runtime policy documents (attached to the App Runner instance role)
# ---------------------------------------------------------------------------

# S3: read/write the four BeeMonitor buckets. No wildcard across all buckets.
task_s3_policy_doc = pulumi.Output.all(
    raw_videos_bucket.arn, processed_bucket.arn,
    models_bucket.arn, user_configs_bucket.arn,
).apply(lambda arns: json.dumps({
    "Version": "2012-10-17",
    "Statement": [
        {
            "Sid": "S3ReadWriteBeeMonitorBuckets",
            "Effect": "Allow",
            "Action": [
                "s3:GetObject",
                "s3:PutObject",
                "s3:DeleteObject",
                "s3:ListBucket",
                "s3:GetObjectAttributes",
            ],
            "Resource": [
                *arns,
                *(f"{a}/*" for a in arns),
            ],
        },
    ],
}))

# ---------------------------------------------------------------------------
# Secrets Manager — Django runtime secrets (values filled out-of-band)
# ---------------------------------------------------------------------------
# Pulumi creates the secret *containers*; the actual values are set with
#   `aws secretsmanager put-secret-value --secret-id <id> --secret-string ...`
# so plaintext never enters source or Pulumi state.

def _secret(logical: str, name: str, description: str) -> aws.secretsmanager.Secret:
    secret = aws.secretsmanager.Secret(
        logical,
        name=f"{prefix}/{name}",
        description=description,
        # Default: AWS-managed KMS key (aws/secretsmanager). Switch to a
        # customer-managed key in 2b if compliance asks for it.
        recovery_window_in_days=7,
    )
    return secret


django_secret_key = _secret(
    "django-secret-key", "django-secret-key",
    "Django SECRET_KEY for the BeeMonitor web app",
)
db_password_secret = _secret(
    "db-password", "db-password",
    "RDS master password (used by Django and migrations)",
)
api_key_pepper = _secret(
    "api-key-pepper", "api-key-pepper",
    "Pepper appended to user API keys before hashing (apps/api/authentication.py)",
)
credential_key_secret = _secret(
    "credential-key", "credential-key",
    "Fernet key encrypting external cloud-source credentials (apps/sources/)",
)
anthropic_api_key_secret = _secret(
    "anthropic-api-key", "anthropic-api-key",
    "Anthropic API key for the in-dashboard setup assistant (apps/setup/)",
)

# Populate the secret values via pulumi_random so they never appear in source.
# pulumi_random keeps the generated value in the (passphrase-encrypted) state
# only; rotating means changing the resource's `keepers` to force regeneration.
django_secret_value = random.RandomPassword(
    "django-secret-key-value",
    length=64,
    special=True,
    override_special="!@#$%^&*()-_=+",
)
aws.secretsmanager.SecretVersion(
    "django-secret-key-v1",
    secret_id=django_secret_key.id,
    secret_string=django_secret_value.result,
)

db_password_value = random.RandomPassword(
    "db-password-value",
    length=32,
    special=False,  # avoid URL-encoding hassles in DATABASE_URL
)
aws.secretsmanager.SecretVersion(
    "db-password-v1",
    secret_id=db_password_secret.id,
    secret_string=db_password_value.result,
)

api_key_pepper_value = random.RandomPassword(
    "api-key-pepper-value",
    length=64,
    special=False,
)
aws.secretsmanager.SecretVersion(
    "api-key-pepper-v1",
    secret_id=api_key_pepper.id,
    secret_string=api_key_pepper_value.result,
)

# Fernet keys are 32 url-safe base64 bytes — generate via RandomBytes.
credential_key_value = random.RandomBytes(
    "credential-key-value",
    length=32,
)
aws.secretsmanager.SecretVersion(
    "credential-key-v1",
    secret_id=credential_key_secret.id,
    # base64.urlsafe_b64encode of 32 bytes is what Fernet expects.
    secret_string=credential_key_value.base64,
)

# The Anthropic key is externally provided (not generated): its value comes from
# the passphrase-encrypted Pulumi config (`pulumi config set --secret
# anthropic-api-key ...`) so it never appears in plaintext source.
aws.secretsmanager.SecretVersion(
    "anthropic-api-key-v1",
    secret_id=anthropic_api_key_secret.id,
    secret_string=config.require_secret("anthropic-api-key"),
)

# The runtime role needs to read these secrets at startup. Restrict to the
# five secret ARNs above.
task_secrets_policy_doc = pulumi.Output.all(
    django_secret_key.arn, db_password_secret.arn,
    api_key_pepper.arn, credential_key_secret.arn,
    anthropic_api_key_secret.arn,
).apply(lambda arns: json.dumps({
    "Version": "2012-10-17",
    "Statement": [{
        "Sid": "ReadBeeMonitorSecrets",
        "Effect": "Allow",
        "Action": [
            "secretsmanager:GetSecretValue",
            "secretsmanager:DescribeSecret",
        ],
        "Resource": list(arns),
    }],
}))


# ---------------------------------------------------------------------------
# VPC + subnets — App Runner VPC connector lives here, RDS lives here too.
# ---------------------------------------------------------------------------
# Pattern mirrors EcoMorph's web stack: a dedicated /16 with two private /20
# subnets across the first two AZs. App Runner reaches AWS services via the VPC
# endpoints below; a NAT gateway (see "Internet egress" below) gives the
# container outbound internet for third-party APIs like Open-Meteo (the device
# weather overlay). AWS-service traffic still prefers the cheaper VPC endpoints.

azs = aws.get_availability_zones(state="available").names[:2]

vpc = aws.ec2.Vpc(
    "web-vpc",
    cidr_block="10.30.0.0/16",
    enable_dns_hostnames=True,
    enable_dns_support=True,
    tags={"Name": f"{prefix}-vpc"},
)

private_subnets = [
    aws.ec2.Subnet(
        f"private-subnet-{i}",
        vpc_id=vpc.id,
        cidr_block=f"10.30.{i * 16}.0/20",
        availability_zone=az,
        tags={"Name": f"{prefix}-private-{az}"},
    )
    for i, az in enumerate(azs)
]

# ---------------------------------------------------------------------------
# Internet egress (NAT) — App Runner's VPC connector routes ALL container egress
# through the private subnets, so they need a NAT gateway to reach the public
# internet (e.g. Open-Meteo, for the device weather overlay). A small public
# subnet with an IGW route hosts the NAT; the private subnets' route table (the
# VPC default) sends 0.0.0.0/0 to it. Cost: ~$32/mo + ~$0.045/GB (weather calls
# are tiny). AWS-service traffic still uses the cheaper VPC endpoints below.
# ---------------------------------------------------------------------------
igw = aws.ec2.InternetGateway(
    "web-igw",
    vpc_id=vpc.id,
    tags={"Name": f"{prefix}-igw"},
)

public_subnet = aws.ec2.Subnet(
    "public-subnet-0",
    vpc_id=vpc.id,
    cidr_block="10.30.250.0/24",
    availability_zone=azs[0],
    map_public_ip_on_launch=True,
    tags={"Name": f"{prefix}-public-{azs[0]}"},
)

public_rt = aws.ec2.RouteTable(
    "public-rt",
    vpc_id=vpc.id,
    routes=[aws.ec2.RouteTableRouteArgs(cidr_block="0.0.0.0/0", gateway_id=igw.id)],
    tags={"Name": f"{prefix}-public-rt"},
)

aws.ec2.RouteTableAssociation(
    "public-rt-assoc",
    subnet_id=public_subnet.id,
    route_table_id=public_rt.id,
)

nat_eip = aws.ec2.Eip(
    "nat-eip",
    domain="vpc",
    tags={"Name": f"{prefix}-nat-eip"},
)

nat_gateway = aws.ec2.NatGateway(
    "nat-gateway",
    allocation_id=nat_eip.id,
    subnet_id=public_subnet.id,
    tags={"Name": f"{prefix}-nat"},
    opts=pulumi.ResourceOptions(depends_on=[igw]),
)

# Private subnets use the VPC default route table (also home to the S3 gateway
# endpoint). Send everything-else to the NAT for outbound internet.
aws.ec2.Route(
    "private-default-to-nat",
    route_table_id=vpc.default_route_table_id,
    destination_cidr_block="0.0.0.0/0",
    nat_gateway_id=nat_gateway.id,
)


rds_sg = aws.ec2.SecurityGroup(
    "rds-sg",
    vpc_id=vpc.id,
    description=f"{prefix} RDS PostgreSQL",
    tags={"Name": f"{prefix}-rds-sg"},
)

app_runner_sg = aws.ec2.SecurityGroup(
    "app-runner-sg",
    vpc_id=vpc.id,
    description=f"{prefix} App Runner VPC connector ENIs",
    egress=[aws.ec2.SecurityGroupEgressArgs(
        from_port=0, to_port=0, protocol="-1", cidr_blocks=["0.0.0.0/0"],
    )],
    tags={"Name": f"{prefix}-apprunner-sg"},
)

aws.ec2.SecurityGroupRule(
    "rds-from-apprunner",
    type="ingress",
    from_port=5432,
    to_port=5432,
    protocol="tcp",
    source_security_group_id=app_runner_sg.id,
    security_group_id=rds_sg.id,
)


# ---------------------------------------------------------------------------
# VPC endpoints — egress_type=VPC routes ALL container egress through the VPC.
# Without these the container can't talk to S3 or Secrets Manager and hangs.
# ---------------------------------------------------------------------------

# S3 gateway endpoint — free, attached to the VPC's default route table.
aws.ec2.VpcEndpoint(
    "s3-gateway-endpoint",
    vpc_id=vpc.id,
    service_name=f"com.amazonaws.{region}.s3",
    vpc_endpoint_type="Gateway",
    route_table_ids=[vpc.default_route_table_id],
)

# Interface endpoints need an SG that lets App Runner ENIs talk to them on 443.
vpc_endpoint_sg = aws.ec2.SecurityGroup(
    "vpc-endpoint-sg",
    vpc_id=vpc.id,
    description=f"{prefix} VPC interface endpoints (HTTPS from App Runner)",
    tags={"Name": f"{prefix}-vpc-endpoint-sg"},
)
aws.ec2.SecurityGroupRule(
    "vpc-endpoint-from-apprunner",
    type="ingress",
    from_port=443,
    to_port=443,
    protocol="tcp",
    source_security_group_id=app_runner_sg.id,
    security_group_id=vpc_endpoint_sg.id,
)

# Secrets Manager interface endpoint (~$7/mo) — container fetches Django
# SECRET_KEY + DB password at boot via the boto3 SecretsManager client.
aws.ec2.VpcEndpoint(
    "secretsmanager-endpoint",
    vpc_id=vpc.id,
    service_name=f"com.amazonaws.{region}.secretsmanager",
    vpc_endpoint_type="Interface",
    subnet_ids=[s.id for s in private_subnets],
    security_group_ids=[vpc_endpoint_sg.id],
    private_dns_enabled=True,
)

# SageMaker Runtime interface endpoint (~$7/mo) — the Django app calls
# invoke_endpoint_async (auto-analysis on Pi upload). With no NAT/IGW, App Runner
# otherwise can't reach runtime.sagemaker.<region>.amazonaws.com and every spawn
# times out after 60s (which also pinned DB connections during upload bursts).
aws.ec2.VpcEndpoint(
    "sagemaker-runtime-endpoint",
    vpc_id=vpc.id,
    service_name=f"com.amazonaws.{region}.sagemaker.runtime",
    vpc_endpoint_type="Interface",
    subnet_ids=[s.id for s in private_subnets],
    security_group_ids=[vpc_endpoint_sg.id],
    private_dns_enabled=True,
)


# ---------------------------------------------------------------------------
# RDS Postgres 16 — the Django database
# ---------------------------------------------------------------------------

db_subnet_group = aws.rds.SubnetGroup(
    "db-subnet-group",
    name=f"{prefix}-db-subnet",
    subnet_ids=[s.id for s in private_subnets],
)

db_instance = aws.rds.Instance(
    "db",
    identifier=f"{prefix}-db",
    engine="postgres",
    engine_version="16",
    # 2 GB: the 1 GB micro swapped, then Postgres went down for 17 minutes
    # with the recount workers and the web on it (2026-11-16, memory/82).
    instance_class="db.t4g.small",
    allocated_storage=20,
    storage_encrypted=True,
    db_name="beemonitor",
    username="beemonitor",
    password=db_password_value.result,
    db_subnet_group_name=db_subnet_group.name,
    vpc_security_group_ids=[rds_sg.id],
    publicly_accessible=False,
    multi_az=False,
    backup_retention_period=7,
    # The `dev` stack is production: keep a final snapshot and refuse
    # deletion until protection is switched off deliberately.
    deletion_protection=True,
    skip_final_snapshot=False,
    final_snapshot_identifier=f"{prefix}-db-final",
    apply_immediately=True,
    auto_minor_version_upgrade=True,
)


# ---------------------------------------------------------------------------
# App Runner — instance role (runtime) and access role (ECR pull)
# ---------------------------------------------------------------------------
# These are App-Runner-specific.

apprunner_instance_role = aws.iam.Role(
    "apprunner-instance-role",
    name=f"{prefix}-apprunner-instance-role",
    assume_role_policy=json.dumps({
        "Version": "2012-10-17",
        "Statement": [{
            "Effect": "Allow",
            "Principal": {"Service": "tasks.apprunner.amazonaws.com"},
            "Action": "sts:AssumeRole",
        }],
    }),
)

# Read/write the four BeeMonitor buckets.
aws.iam.RolePolicy(
    "apprunner-s3-access",
    role=apprunner_instance_role.id,
    name="s3-access",
    policy=task_s3_policy_doc,
)

# Read the four Secrets Manager secrets at container startup.
aws.iam.RolePolicy(
    "apprunner-secrets-read",
    role=apprunner_instance_role.id,
    name="secrets-read",
    policy=task_secrets_policy_doc,
)

# Transactional email through SES (password reset, account notices). This
# policy was first attached by hand under the same name; declaring it here
# adopts it (PutRolePolicy overwrites by name) and adds ses:GetAccount, which
# the Email status page (/accounts/email/) uses to show whether SES is still
# sandboxed. The sending identity (beemonitor.edwardamoah.com, Easy DKIM) and
# SES production access stay manual — see memory/21 and memory/50 §11 step 0.
aws.iam.RolePolicy(
    "apprunner-ses-send",
    role=apprunner_instance_role.id,
    name="beemonitor-ses-send",
    policy=json.dumps({
        "Version": "2012-10-17",
        "Statement": [
            {
                "Sid": "SESSendTransactional",
                "Effect": "Allow",
                "Action": ["ses:SendEmail", "ses:SendRawEmail"],
                # identity/* rather than the domain alone: in the SES sandbox
                # the recipient's identity is authorized too. The From
                # condition stops the app sending as the personal verified
                # addresses.
                "Resource": f"arn:aws:ses:{region}:{account_id}:identity/*",
                "Condition": {
                    "StringLike": {"ses:FromAddress": "*@beemonitor.edwardamoah.com"},
                },
            },
            {
                "Sid": "SESReadAccountStatus",
                "Effect": "Allow",
                "Action": ["ses:GetAccount"],
                "Resource": "*",
            },
        ],
    }),
)

apprunner_access_role = aws.iam.Role(
    "apprunner-access-role",
    name=f"{prefix}-apprunner-access-role",
    assume_role_policy=json.dumps({
        "Version": "2012-10-17",
        "Statement": [{
            "Effect": "Allow",
            "Principal": {"Service": "build.apprunner.amazonaws.com"},
            "Action": "sts:AssumeRole",
        }],
    }),
)
aws.iam.RolePolicyAttachment(
    "apprunner-ecr-pull",
    role=apprunner_access_role.name,
    policy_arn="arn:aws:iam::aws:policy/service-role/AWSAppRunnerServicePolicyForECRAccess",
)

# Attach the SageMaker django-invoke policy so the running container can
# invoke the BeeMonitor inference endpoint. The policy is created by the
# separate `infra/aws-sagemaker/` stack; the ARN follows naming convention
# so we don't need a StackReference.
sm_django_invoke_policy_arn = (
    f"arn:aws:iam::{account_id}:policy/beemonitor-sm-{env}-django-invoke"
)
aws.iam.RolePolicyAttachment(
    "apprunner-sagemaker-invoke",
    role=apprunner_instance_role.name,
    policy_arn=sm_django_invoke_policy_arn,
)

# Attach the SageMaker django-training policy (create/describe training jobs +
# pass the training role + manifest/result S3 I/O). Same naming convention, also
# from the aws-sagemaker stack.
aws.iam.RolePolicyAttachment(
    "apprunner-sagemaker-training",
    role=apprunner_instance_role.name,
    policy_arn=f"arn:aws:iam::{account_id}:policy/beemonitor-sm-{env}-django-training",
)


# ---------------------------------------------------------------------------
# Recounts off the web (memory/81): an SQS queue the web sends runs to, and a
# Lambda in the web's own image that recounts them several at a time. The
# web's recount loop was one thread a worker on the instance's one vCPU.
# ---------------------------------------------------------------------------

recount_dlq = aws.sqs.Queue(
    "recount-dlq",
    name=f"{prefix}-recount-dlq",
    message_retention_seconds=14 * 24 * 3600,
)
recount_queue = aws.sqs.Queue(
    "recount-queue",
    name=f"{prefix}-recount",
    # Six times the worker's timeout, as Lambda asks for an SQS source.
    visibility_timeout_seconds=6 * 900,
    message_retention_seconds=4 * 24 * 3600,
    redrive_policy=recount_dlq.arn.apply(lambda arn: json.dumps(
        {"deadLetterTargetArn": arn, "maxReceiveCount": 3})),
)

# The web sends to it.
aws.iam.RolePolicy(
    "apprunner-recount-send",
    role=apprunner_instance_role.id,
    name="recount-queue-send",
    policy=recount_queue.arn.apply(lambda arn: json.dumps({
        "Version": "2012-10-17",
        "Statement": [{"Effect": "Allow", "Action": ["sqs:SendMessage"], "Resource": arn}],
    })),
)

recount_role = aws.iam.Role(
    "recount-lambda-role",
    name=f"{prefix}-recount-lambda-role",
    assume_role_policy=json.dumps({
        "Version": "2012-10-17",
        "Statement": [{
            "Effect": "Allow",
            "Principal": {"Service": "lambda.amazonaws.com"},
            "Action": "sts:AssumeRole",
        }],
    }),
)
aws.iam.RolePolicyAttachment(
    "recount-lambda-vpc",
    role=recount_role.name,
    policy_arn="arn:aws:iam::aws:policy/service-role/AWSLambdaVPCAccessExecutionRole",
)
aws.iam.RolePolicy("recount-lambda-s3", role=recount_role.id, name="s3-access",
                   policy=task_s3_policy_doc)
aws.iam.RolePolicy("recount-lambda-secrets", role=recount_role.id, name="secrets-read",
                   policy=task_secrets_policy_doc)
aws.iam.RolePolicy(
    "recount-lambda-sqs",
    role=recount_role.id,
    name="recount-queue-consume",
    policy=recount_queue.arn.apply(lambda arn: json.dumps({
        "Version": "2012-10-17",
        "Statement": [{"Effect": "Allow",
                       "Action": ["sqs:ReceiveMessage", "sqs:DeleteMessage",
                                  "sqs:GetQueueAttributes", "sqs:ChangeMessageVisibility"],
                       "Resource": arn}],
    })),
)
# Lambda pulls the function's image from the web's repository.
aws.ecr.RepositoryPolicy(
    "web-ecr-lambda-pull",
    repository=ecr_repo.name,
    policy=json.dumps({
        "Version": "2012-10-17",
        "Statement": [{
            "Sid": "LambdaPull",
            "Effect": "Allow",
            "Principal": {"Service": "lambda.amazonaws.com"},
            "Action": ["ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"],
            "Condition": {"StringLike": {
                "aws:sourceArn": f"arn:aws:lambda:{region}:{account_id}:function:*"}},
        }],
    }),
)
# CI points the function at each new web image (deploy.yml).
recount_function_name = f"{prefix}-recount"
aws.iam.RolePolicy(
    "github-actions-recount-deploy",
    role=gh_role.id,
    name="recount-lambda-deploy",
    policy=json.dumps({
        "Version": "2012-10-17",
        "Statement": [{
            "Effect": "Allow",
            "Action": ["lambda:UpdateFunctionCode", "lambda:GetFunction"],
            "Resource": f"arn:aws:lambda:{region}:{account_id}:function:{recount_function_name}",
        }],
    }),
)
# Workers at once: the database's memory and connections are the limit.
recount_concurrency = int(config.get("recount-concurrency") or "8")

pulumi.export("recount_queue_url", recount_queue.url)


# ---------------------------------------------------------------------------
# App Runner service — gated on `deploy-service` (two-pass deploy)
# ---------------------------------------------------------------------------
# Pass 1: deploy-service=false → everything above gets created (VPC, RDS,
# roles, secret values populated). Then push the image to ECR.
# Pass 2: flip to true → App Runner service launches against that image.

if deploy_service:
    vpc_connector = aws.apprunner.VpcConnector(
        "vpc-connector",
        vpc_connector_name=f"{prefix}-vpc-connector",
        subnets=[s.id for s in private_subnets],
        security_groups=[app_runner_sg.id],
    )

    image_uri = pulumi.Output.concat(ecr_repo.repository_url, ":", image_tag)

    env_vars = pulumi.Output.all(
        db_instance.address,
        db_instance.port,
        db_instance.db_name,
        db_instance.username,
        raw_videos_bucket.bucket,
        processed_bucket.bucket,
        models_bucket.bucket,
        user_configs_bucket.bucket,
    ).apply(lambda args: {
        "DJANGO_ENV": "production",
        # App Runner's internal health check probes with an unpredictable Host
        # header; the wildcard ALLOWED_HOSTS is safe because only the
        # App Runner edge can reach the container, and password-reset links
        # use SITE_DOMAIN rather than the Host header.
        "ALLOWED_HOSTS": "*",
        # Same-origin posts pass on whichever host serves the page; this only
        # needs the custom domain, not every App Runner customer's origin.
        "CSRF_TRUSTED_ORIGINS": "https://beemonitor.edwardamoah.com",
        # Reset links must not be built from the request's Host header.
        "SITE_DOMAIN": "beemonitor.edwardamoah.com",
        "AWS_REGION": region,
        "DB_HOST": args[0],
        "DB_PORT": str(args[1]),
        "DB_NAME": args[2],
        "DB_USER": args[3],
        "AWS_S3_BUCKET_RAW_VIDEOS": args[4],
        "AWS_S3_BUCKET_PROCESSED": args[5],
        "AWS_S3_BUCKET_MODELS": args[6],
        "AWS_S3_BUCKET_USER_CONFIGS": args[7],
        # SageMaker (Phase 4) — set by convention; the SM stack owns the names.
        # Blanked when analysis-enabled=false so uploads don't spawn jobs.
        "SAGEMAKER_ENDPOINT_NAME": f"beemonitor-sm-{env}" if analysis_enabled else "",
        # SAM 3 tracking and pre-annotation route here. Without it
        # analysis.views._tracking_endpoint falls back to the default endpoint —
        # a g4dn/T4, which its own docstring says OOMs on SAM 3. The endpoint has
        # existed since deploy-sam3 was flipped on; this variable did not, so
        # every SAM 3 run was silently landing on the T4.
        "SAGEMAKER_SAM3_ENDPOINT_NAME": f"beemonitor-sm-{env}-sam3" if analysis_enabled else "",
        "SAGEMAKER_INPUT_BUCKET": f"beemonitor-sm-{env}-input-{account_id}",
        "SAGEMAKER_OUTPUT_BUCKET": f"beemonitor-sm-{env}-output-{account_id}",
        # Fine-tuning (SageMaker training jobs) — names by convention from the SM
        # stack; Django passes the role + image to create_training_job.
        "SAGEMAKER_TRAINING_ROLE_ARN": f"arn:aws:iam::{account_id}:role/beemonitor-sm-{env}-training-exec-role",
        "SAGEMAKER_TRAINING_IMAGE": f"{account_id}.dkr.ecr.{region}.amazonaws.com/beemonitor-sm-{env}-training:latest",
        # Long videos are tracked as multiple chunked invocations (memory/27
        # §7d). Requires the range-aware GPU image on the endpoint — enabled
        # 2026-07-14 (set live via update-service; kept here so pulumi up
        # doesn't revert it).
        "BEEMONITOR_CHUNK_TRACKING": "1",
        # Frame sampling backend (memory/38): "local" samples in the web
        # process; "sagemaker" sends clips to the SAM 3 endpoint, which samples
        # and pre-labels in one pass. Switch with
        #   pulumi config set sampling-backend sagemaker && pulumi up
        # only after the endpoint runs an image with the sample_label task.
        "SAMPLING_BACKEND": config.get("sampling-backend") or "local",
        # GPU requests on EC2 via AWS Batch, SageMaker as failover (memory/94).
        # "ec2_batch" only once infra/aws-gpu-batch is up on an image with
        # batch_worker.py:  pulumi config set gpu-primary-backend ec2_batch && pulumi up
        "GPU_PRIMARY_BACKEND": config.get("gpu-primary-backend") or "sagemaker",
        "GPU_FAILOVER_AFTER_MIN": config.get("gpu-failover-after-min") or "15",
        # Raw footage retention (apps/videos/retention.py). Starts as a dry run
        # that only reports on /platform/; once the numbers look right:
        #   pulumi config set raw-footage-deletion on && pulumi up
        "RAW_FOOTAGE_DELETION": config.get("raw-footage-deletion") or "dry_run",
    })
    # Recounts go to the queue (memory/81).
    env_vars = pulumi.Output.all(env_vars, recount_queue.url).apply(
        lambda args: {**args[0], "BEEMONITOR_RECOUNT_QUEUE_URL": args[1]})

    runtime_secrets = pulumi.Output.all(
        django_secret_key.arn,
        db_password_secret.arn,
        api_key_pepper.arn,
        credential_key_secret.arn,
        anthropic_api_key_secret.arn,
    ).apply(lambda arns: {
        "DJANGO_SECRET_KEY": arns[0],
        "DB_PASSWORD": arns[1],
        "BEEMONITOR_API_KEY_PEPPER": arns[2],
        "BEEMONITOR_CREDENTIAL_KEY": arns[3],
        "ANTHROPIC_API_KEY": arns[4],
    })

    web_service = aws.apprunner.Service(
        "web",
        service_name=f"{prefix}-web",
        source_configuration=aws.apprunner.ServiceSourceConfigurationArgs(
            authentication_configuration=aws.apprunner.ServiceSourceConfigurationAuthenticationConfigurationArgs(
                access_role_arn=apprunner_access_role.arn,
            ),
            auto_deployments_enabled=True,
            image_repository=aws.apprunner.ServiceSourceConfigurationImageRepositoryArgs(
                image_identifier=image_uri,
                image_repository_type="ECR",
                image_configuration=aws.apprunner.ServiceSourceConfigurationImageRepositoryImageConfigurationArgs(
                    port="8000",
                    runtime_environment_variables=env_vars,
                    runtime_environment_secrets=runtime_secrets,
                ),
            ),
        ),
        instance_configuration=aws.apprunner.ServiceInstanceConfigurationArgs(
            cpu=instance_cpu,
            memory=instance_memory,
            instance_role_arn=apprunner_instance_role.arn,
        ),
        network_configuration=aws.apprunner.ServiceNetworkConfigurationArgs(
            egress_configuration=aws.apprunner.ServiceNetworkConfigurationEgressConfigurationArgs(
                egress_type="VPC",
                vpc_connector_arn=vpc_connector.arn,
            ),
        ),
        health_check_configuration=aws.apprunner.ServiceHealthCheckConfigurationArgs(
            protocol="HTTP",
            # /accounts/login/ is the cheapest known-200 route on the Django app
            # (no DB writes, renders quickly). Same choice EcoMorph made.
            path="/accounts/login/",
            interval=10,
            timeout=5,
            healthy_threshold=1,
            unhealthy_threshold=5,
        ),
    )

    pulumi.export("web_service_url", pulumi.Output.concat("https://", web_service.service_url))

    # The recount worker: the web's image, its environment, its network.
    # Secrets come from Secrets Manager at start (recount_lambda.load_secrets).
    # Lambda sets AWS_REGION (and the other reserved keys) itself and refuses
    # a function that sets them (2026-11-15: "reserved keys ... AWS_REGION").
    lambda_reserved = {"AWS_REGION", "AWS_DEFAULT_REGION", "AWS_ACCESS_KEY_ID",
                       "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_EXECUTION_ENV",
                       "LAMBDA_TASK_ROOT", "LAMBDA_RUNTIME_DIR", "_HANDLER", "_X_AMZN_TRACE_ID"}
    recount_env = pulumi.Output.all(env_vars, runtime_secrets).apply(lambda args: {
        **{k: v for k, v in args[0].items()
           if k != "BEEMONITOR_RECOUNT_QUEUE_URL" and k not in lambda_reserved
           and not k.startswith("AWS_LAMBDA_")},
        "BEEMONITOR_SECRETS": json.dumps(args[1]),
        "BEEMONITOR_RECONCILE_DISABLED": "1",
    })
    recount_function = aws.lambda_.Function(
        "recount",
        name=recount_function_name,
        package_type="Image",
        image_uri=image_uri,
        image_config=aws.lambda_.FunctionImageConfigArgs(
            entry_points=["python", "-m", "apps.pipelines.recount_lambda"],
            working_directory="/app/beemonitor_web",
        ),
        role=recount_role.arn,
        architectures=["x86_64"],
        # Detecting a clip's tubes runs a YOLO model on a few frames on CPU
        # (memory/82): more memory is more CPU. /tmp holds the model's ONNX copy.
        memory_size=3072,
        ephemeral_storage=aws.lambda_.FunctionEphemeralStorageArgs(size=2048),
        timeout=900,
        environment=aws.lambda_.FunctionEnvironmentArgs(variables=recount_env),
        vpc_config=aws.lambda_.FunctionVpcConfigArgs(
            subnet_ids=[s.id for s in private_subnets],
            # The App Runner connector's group: RDS and the endpoints let it in.
            security_group_ids=[app_runner_sg.id],
        ),
        # CI moves it to each new image; Pulumi doesn't move it back.
        opts=pulumi.ResourceOptions(ignore_changes=["image_uri"]),
    )
    aws.lambda_.EventSourceMapping(
        "recount-from-queue",
        event_source_arn=recount_queue.arn,
        function_name=recount_function.arn,
        batch_size=1,
        function_response_types=["ReportBatchItemFailures"],
        scaling_config=aws.lambda_.EventSourceMappingScalingConfigArgs(
            maximum_concurrency=recount_concurrency),
    )
    pulumi.export("recount_function", recount_function.name)

    # -----------------------------------------------------------------------
    # The paper archive (memory/85): a one-off ECS task on the web's image
    # that runs `manage.py export_hf_release` next to the clips, so 1.26 TB
    # goes S3 -> Hugging Face without passing through a laptop. Nothing runs
    # until someone starts the task (the exported command); off by default:
    #   pulumi config set hf-export true && pulumi up
    # The Hub token is set by hand, never in source or Pulumi state:
    #   aws secretsmanager put-secret-value --secret-id beemonitor-dev/hf-token --secret-string hf_...
    # -----------------------------------------------------------------------
    if config.get_bool("hf-export"):
        hf_token_secret = _secret(
            "hf-token", "hf-token",
            "Hugging Face write token for the paper archive (export_hf_release)",
        )
        jobs_cluster = aws.ecs.Cluster("jobs-cluster", name=f"{prefix}-jobs")
        hf_logs = aws.cloudwatch.LogGroup(
            "hf-export-logs", name=f"/ecs/{prefix}-hf-export", retention_in_days=30)

        _ecs_trust = json.dumps({
            "Version": "2012-10-17",
            "Statement": [{"Effect": "Allow", "Principal": {"Service": "ecs-tasks.amazonaws.com"},
                           "Action": "sts:AssumeRole"}],
        })
        # Execution role: pull the image, write logs, hand the secrets to the container.
        hf_exec_role = aws.iam.Role("hf-export-exec-role", name=f"{prefix}-hf-export-exec",
                                    assume_role_policy=_ecs_trust)
        aws.iam.RolePolicyAttachment(
            "hf-export-exec-policy", role=hf_exec_role.name,
            policy_arn="arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy")
        aws.iam.RolePolicy(
            "hf-export-exec-secrets", role=hf_exec_role.id, name="secrets-read",
            policy=pulumi.Output.all(
                django_secret_key.arn, db_password_secret.arn, api_key_pepper.arn,
                credential_key_secret.arn, hf_token_secret.arn,
            ).apply(lambda arns: json.dumps({
                "Version": "2012-10-17",
                "Statement": [{"Effect": "Allow", "Action": ["secretsmanager:GetSecretValue"],
                               "Resource": list(arns)}],
            })))
        # Task role: read the clips, frames and models; write only its own
        # private notes (reviewer key, check report) under hf_release/.
        hf_task_role = aws.iam.Role("hf-export-task-role", name=f"{prefix}-hf-export-task",
                                    assume_role_policy=_ecs_trust)
        aws.iam.RolePolicy(
            "hf-export-task-s3", role=hf_task_role.id, name="s3-read-and-notes",
            policy=pulumi.Output.all(
                raw_videos_bucket.arn, processed_bucket.arn, models_bucket.arn,
            ).apply(lambda arns: json.dumps({
                "Version": "2012-10-17",
                "Statement": [
                    {"Sid": "ReadClipsFramesModels", "Effect": "Allow",
                     "Action": ["s3:GetObject", "s3:ListBucket", "s3:GetObjectAttributes"],
                     "Resource": [*arns, *(f"{a}/*" for a in arns)]},
                    {"Sid": "WritePrivateNotes", "Effect": "Allow", "Action": ["s3:PutObject"],
                     "Resource": f"{arns[2]}/hf_release/*"},
                ],
            })))

        hf_container = pulumi.Output.all(
            image_uri, env_vars, runtime_secrets, hf_token_secret.arn, hf_logs.name,
        ).apply(lambda a: json.dumps([{
            "name": "export",
            "image": a[0],
            "essential": True,
            "workingDirectory": "/app/beemonitor_web",
            "command": ["python", "manage.py", "export_hf_release", "check",
                        "--repo", "eai6/beemonitor-2024"],
            "environment": [{"name": k, "value": v} for k, v in {
                **a[1], "BEEMONITOR_RECONCILE_DISABLED": "1",
                "HF_HUB_DISABLE_PROGRESS_BARS": "1"}.items()],
            "secrets": [{"name": k, "valueFrom": v} for k, v in {
                **{k: v for k, v in a[2].items() if k != "ANTHROPIC_API_KEY"},
                "HF_TOKEN": a[3]}.items()],
            "logConfiguration": {"logDriver": "awslogs", "options": {
                "awslogs-group": a[4], "awslogs-region": region,
                "awslogs-stream-prefix": "export"}},
        }]))
        hf_task = aws.ecs.TaskDefinition(
            "hf-export-task",
            family=f"{prefix}-hf-export",
            requires_compatibilities=["FARGATE"],
            network_mode="awsvpc",
            cpu="2048",
            memory="8192",
            # A site-day of clips is at most ~45 GB on disk at once.
            ephemeral_storage=aws.ecs.TaskDefinitionEphemeralStorageArgs(size_in_gib=200),
            runtime_platform=aws.ecs.TaskDefinitionRuntimePlatformArgs(
                operating_system_family="LINUX", cpu_architecture="X86_64"),
            execution_role_arn=hf_exec_role.arn,
            task_role_arn=hf_task_role.arn,
            container_definitions=hf_container,
        )
        # The public subnet with a public IP: the upload goes straight out of
        # the internet gateway instead of through the NAT (which would add
        # ~$0.045/GB). The App Runner group lets it reach RDS and the endpoints.
        pulumi.export("hf_export_run_task", pulumi.Output.all(
            jobs_cluster.name, hf_task.family, public_subnet.id, app_runner_sg.id,
        ).apply(lambda a: (
            f"aws ecs run-task --cluster {a[0]} --task-definition {a[1]} --launch-type FARGATE "
            f"--network-configuration 'awsvpcConfiguration={{subnets=[{a[2]}],"
            f"securityGroups=[{a[3]}],assignPublicIp=ENABLED}}' "
            "--overrides '{\"containerOverrides\":[{\"name\":\"export\",\"command\":"
            "[\"python\",\"manage.py\",\"export_hf_release\",\"<step>\",\"--repo\",\"eai6/beemonitor-2024\"]}]}'"
        )))
        pulumi.export("hf_export_logs", hf_logs.name)


# ---------------------------------------------------------------------------
# Outputs — surfaced for CI workflows + the Phase 2b stack
# ---------------------------------------------------------------------------

pulumi.export("aws_account_id", account_id)
pulumi.export("aws_region", region)

pulumi.export("ecr_repo_url", ecr_repo.repository_url)
pulumi.export("ecr_repo_arn", ecr_repo.arn)

pulumi.export("github_actions_role_arn", gh_role.arn)

pulumi.export("secret_django_secret_key_arn", django_secret_key.arn)
pulumi.export("secret_db_password_arn", db_password_secret.arn)
pulumi.export("secret_api_key_pepper_arn", api_key_pepper.arn)
pulumi.export("secret_credential_key_arn", credential_key_secret.arn)

pulumi.export("bucket_raw_videos", raw_videos_bucket.bucket)
pulumi.export("bucket_processed", processed_bucket.bucket)
pulumi.export("bucket_models", models_bucket.bucket)
pulumi.export("bucket_user_configs", user_configs_bucket.bucket)

pulumi.export("vpc_id", vpc.id)
pulumi.export("private_subnet_ids", [s.id for s in private_subnets])
pulumi.export("rds_endpoint", db_instance.endpoint)
pulumi.export("rds_address", db_instance.address)
pulumi.export("apprunner_instance_role_arn", apprunner_instance_role.arn)
pulumi.export("apprunner_access_role_arn", apprunner_access_role.arn)
