"""
Pulumi IaC: BeeMonitor GPU jobs on plain EC2 via AWS Batch (memory/94).

Why: SageMaker's ml.* GPU pool ran out of g5 on 2026-12-08 and the SAM 3
endpoint sat without an instance for hours. EC2 draws on a far larger pool, and
Batch picks whichever listed type/AZ has capacity at launch time. Nothing runs
(or costs) while a queue is empty. SageMaker stays as Django's failover.

One lane per SageMaker endpoint:

    Django puts s3://<input>/batch-requests/<lane>/<job_id>.json
      -> S3 "Object Created" -> EventBridge rule (per lane)
           -> SQS work queue (+ DLQ)             (what the lane's workers drain)
           -> scaler Lambda -> batch:SubmitJob   (starts 0..max-workers)
    Batch compute env (EC2 on-demand, min 0 vCPU) launches a GPU instance
      -> worker = the SageMaker image, `python /opt/program/batch_worker.py`
      -> s3://<output>/batch-output/<job_id>.out   (Django polls this)
    queue empty for IDLE_EXIT_S -> worker exits -> Batch terminates the instance

    main  replaces beemonitor-sm-dev       (YOLO tracking etc.; CPU-bound, a T4 is fine)
    sam3  replaces beemonitor-sm-dev-sam3  (SAM 3: a >= 24 GB GPU, one job per GPU)

Uses the SageMaker stack's buckets and ECR image by name; creates none of them.
This stack OWNS the input bucket's notification configuration (EventBridge on);
the SageMaker stack must never define one.
No NAT gateway: instances sit in the default VPC's public subnets with a public
IP and a security group that allows no inbound traffic.
"""

import json

import pulumi
import pulumi_aws as aws

config = pulumi.Config()
env = config.get("environment") or "dev"
image_tag = config.require("image-tag")  # == beemonitor-sagemaker:image-tag
if image_tag.startswith("SET-"):
    raise ValueError("Set beemonitor-gpu-batch:image-tag to the SageMaker stack's "
                     "image-tag (a build that contains batch_worker.py).")
# Cancel a worker job that has waited this long for capacity of ANY listed type
# in any AZ, so it can't block the queue; the scaler submits a fresh one on its
# next tick, and Django's failover covers the requests themselves.
capacity_wait_s = config.get_int("capacity-wait-s") or 1200
idle_exit_s = config.get_int("idle-exit-s") or 180
# The image is ~9.7 GB; the pull dominates a cold start.
root_volume_gb = config.get_int("root-volume-gb") or 100

# Each type AND size is its own capacity pool, so the lists mix families and
# sizes, cheapest first. g7/g7e (Blackwell) are left out: the image is CUDA
# 12.6 and has no kernels for them.
LANES = {
    # YOLO tracking is CPU-bound and uses 1-4.5 GB of GPU memory: any GPU fits.
    "main": {
        "instance_types": config.get_object("main-instance-types") or [
            "g4dn.xlarge", "g4dn.2xlarge", "g6.xlarge", "g5.xlarge",
            "g6.2xlarge", "g5.2xlarge",
        ],
        "max_workers": config.get_int("main-max-workers") or 4,
    },
    # SAM 3 needs a 24 GB GPU: every type here has one (A10G, L4, L40S).
    "sam3": {
        "instance_types": config.get_object("sam3-instance-types") or [
            "g6.xlarge", "g5.xlarge", "g6.2xlarge", "g5.2xlarge", "g6e.xlarge",
            "g6.4xlarge", "g5.4xlarge", "gr6.4xlarge", "g6e.2xlarge",
        ],
        "max_workers": config.get_int("sam3-max-workers") or 4,
    },
}

prefix = f"beemonitor-gpu-{env}"
account_id = aws.get_caller_identity().account_id
region = aws.get_region().region
sm_prefix = f"beemonitor-sm-{env}"
input_bucket = f"{sm_prefix}-input-{account_id}"
output_bucket = f"{sm_prefix}-output-{account_id}"
raw_videos_bucket = f"beemonitor-{env}-raw-videos-{account_id}"
processed_bucket = f"beemonitor-{env}-processed-{account_id}"
models_bucket = f"beemonitor-{env}-models-{account_id}"
user_configs_bucket = f"beemonitor-{env}-user-configs-{account_id}"
image_uri = f"{account_id}.dkr.ecr.{region}.amazonaws.com/{sm_prefix}:{image_tag}"
REQUEST_PREFIX = "batch-requests/"


def _assume(service: str) -> str:
    return json.dumps({"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow", "Principal": {"Service": service},
        "Action": "sts:AssumeRole"}]})


def _s3(bucket: str) -> list:
    return [f"arn:aws:s3:::{bucket}", f"arn:aws:s3:::{bucket}/*"]


# ============================================================================
# Shared: input-bucket events, network, instance + execution roles, logs
# ============================================================================
# S3 can't send one prefix to two destinations, so events go through
# EventBridge, which fans out (queue + scaler). The input bucket had no
# notification configuration before. Only ONE stack may own this resource.
aws.s3.BucketNotification("input-bucket-eventbridge",
                          bucket=input_bucket, eventbridge=True)

default_vpc = aws.ec2.get_vpc(default=True)
default_subnets = aws.ec2.get_subnets(filters=[
    aws.ec2.GetSubnetsFilterArgs(name="vpc-id", values=[default_vpc.id]),
    aws.ec2.GetSubnetsFilterArgs(name="default-for-az", values=["true"]),
])

worker_sg = aws.ec2.SecurityGroup(
    "gpu-worker-sg",
    name=f"{prefix}-worker",
    description="BeeMonitor GPU workers: no inbound; outbound to S3/ECR/SQS/logs",
    vpc_id=default_vpc.id,
    egress=[aws.ec2.SecurityGroupEgressArgs(
        protocol="-1", from_port=0, to_port=0, cidr_blocks=["0.0.0.0/0"],
        ipv6_cidr_blocks=["::/0"])],
)

# The EC2 instance's role (ECS agent: register, pull from ECR, write logs).
instance_role = aws.iam.Role("gpu-instance-role", name=f"{prefix}-instance",
                             assume_role_policy=_assume("ec2.amazonaws.com"))
aws.iam.RolePolicyAttachment(
    "gpu-instance-ecs", role=instance_role.name,
    policy_arn="arn:aws:iam::aws:policy/service-role/AmazonEC2ContainerServiceforEC2Role")
instance_profile = aws.iam.InstanceProfile("gpu-instance-profile",
                                           name=f"{prefix}-instance",
                                           role=instance_role.name)

# Pulls the image and writes logs on the container's behalf.
execution_role = aws.iam.Role("gpu-execution-role", name=f"{prefix}-execution",
                              assume_role_policy=_assume("ecs-tasks.amazonaws.com"))
aws.iam.RolePolicyAttachment(
    "gpu-execution-ecs", role=execution_role.name,
    policy_arn="arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy")

log_group = aws.cloudwatch.LogGroup("gpu-worker-logs", name=f"/aws/batch/{prefix}",
                                    retention_in_days=14)

# Root volume big enough for the image, with extra gp3 throughput so the image
# pull and extraction are not disk-bound on a cold start.
launch_template = aws.ec2.LaunchTemplate(
    "gpu-worker-lt",
    name=f"{prefix}-worker",
    block_device_mappings=[aws.ec2.LaunchTemplateBlockDeviceMappingArgs(
        device_name="/dev/xvda",
        ebs=aws.ec2.LaunchTemplateBlockDeviceMappingEbsArgs(
            volume_size=root_volume_gb, volume_type="gp3",
            iops=8000, throughput=1000, delete_on_termination="true",
            encrypted="true"),
    )],
    metadata_options=aws.ec2.LaunchTemplateMetadataOptionsArgs(
        http_tokens="required", http_endpoint="enabled",
        http_put_response_hop_limit=2),
)

scaler_role = aws.iam.Role("gpu-scaler-role", name=f"{prefix}-scaler",
                           assume_role_policy=_assume("lambda.amazonaws.com"))
aws.iam.RolePolicyAttachment(
    "gpu-scaler-logs", role=scaler_role.name,
    policy_arn="arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole")

# Backstop every 5 min: restarts workers if one died with requests still queued.
tick = aws.cloudwatch.EventRule("gpu-scaler-tick", name=f"{prefix}-scaler-tick",
                                schedule_expression="rate(5 minutes)")


# ============================================================================
# Per lane: queue, event rule, job role, compute env, job queue, job def, scaler
# ============================================================================
def lane(name: str, spec: dict) -> dict:
    lp = f"{prefix}-{name}"
    request_prefix = f"{REQUEST_PREFIX}{name}/"

    dlq = aws.sqs.Queue(f"{name}-dlq", name=f"{lp}-dlq",
                        message_retention_seconds=14 * 24 * 3600)
    queue = aws.sqs.Queue(
        f"{name}-queue",
        name=lp,
        # The worker extends this with a heartbeat while a job runs (videos run
        # 10+ min); a crashed worker's message comes back after it.
        visibility_timeout_seconds=300,
        message_retention_seconds=4 * 24 * 3600,
        receive_wait_time_seconds=20,
        redrive_policy=dlq.arn.apply(lambda arn: json.dumps(
            {"deadLetterTargetArn": arn, "maxReceiveCount": 3})),
    )

    rule = aws.cloudwatch.EventRule(
        f"{name}-request-created",
        name=f"{lp}-request-created",
        description=f"A GPU request was written under {request_prefix}",
        event_pattern=json.dumps({
            "source": ["aws.s3"],
            "detail-type": ["Object Created"],
            "detail": {
                "bucket": {"name": [input_bucket]},
                "object": {"key": [{"prefix": request_prefix}]},
            },
        }),
    )
    aws.sqs.QueuePolicy(
        f"{name}-queue-policy",
        queue_url=queue.id,
        policy=pulumi.Output.all(queue.arn, rule.arn).apply(
            lambda a: json.dumps({"Version": "2012-10-17", "Statement": [{
                "Effect": "Allow",
                "Principal": {"Service": "events.amazonaws.com"},
                "Action": "sqs:SendMessage",
                "Resource": a[0],
                "Condition": {"ArnEquals": {"aws:SourceArn": a[1]}},
            }]})),
    )
    aws.cloudwatch.EventTarget(f"{name}-request-to-queue", rule=rule.name, arn=queue.arn)

    # The container's role: what the SageMaker execution role has, plus its queue.
    job_role = aws.iam.Role(f"{name}-job-role", name=f"{lp}-job",
                            assume_role_policy=_assume("ecs-tasks.amazonaws.com"))
    aws.iam.RolePolicy(
        f"{name}-job-policy", role=job_role.id,
        policy=queue.arn.apply(lambda q: json.dumps({"Version": "2012-10-17", "Statement": [
            # ListBucket makes a withdrawn (deleted) request read as 404, not 403.
            {"Sid": "ReadRequests", "Effect": "Allow",
             "Action": ["s3:GetObject", "s3:ListBucket"], "Resource": _s3(input_bucket)},
            # .out / .err / .started claim, and sample_label's own result file.
            {"Sid": "WriteResults", "Effect": "Allow",
             "Action": ["s3:PutObject", "s3:GetObject", "s3:ListBucket"],
             "Resource": _s3(output_bucket)},
            {"Sid": "ReadRawVideos", "Effect": "Allow",
             "Action": ["s3:GetObject", "s3:ListBucket"], "Resource": _s3(raw_videos_bucket)},
            {"Sid": "WriteProcessed", "Effect": "Allow",
             "Action": ["s3:PutObject", "s3:GetObject", "s3:ListBucket"],
             "Resource": _s3(processed_bucket)},
            {"Sid": "ReadModels", "Effect": "Allow",
             "Action": ["s3:GetObject", "s3:ListBucket"], "Resource": _s3(models_bucket)},
            {"Sid": "Queue", "Effect": "Allow",
             "Action": ["sqs:ReceiveMessage", "sqs:DeleteMessage",
                        "sqs:ChangeMessageVisibility", "sqs:GetQueueAttributes"],
             "Resource": q},
        ]})))

    compute_env = aws.batch.ComputeEnvironment(
        f"{name}-ce",
        name=f"{lp}-ondemand",
        type="MANAGED",
        compute_resources=aws.batch.ComputeEnvironmentComputeResourcesArgs(
            type="EC2",
            # Tries the listed types, best fit first, moving to others when one
            # has no capacity; spreads across every subnet (AZ) given.
            allocation_strategy="BEST_FIT_PROGRESSIVE",
            min_vcpus=0,
            desired_vcpus=0,
            # Room for max-workers on the largest listed size (16 vCPU); the
            # scaler, not this, caps how many GPUs run.
            max_vcpus=16 * spec["max_workers"],
            instance_types=spec["instance_types"],
            subnets=default_subnets.ids,
            security_group_ids=[worker_sg.id],
            instance_role=instance_profile.arn,
            launch_template=aws.batch.ComputeEnvironmentComputeResourcesLaunchTemplateArgs(
                launch_template_id=launch_template.id, version="$Latest"),
            # ECS-optimized AL2023 AMI with the NVIDIA driver.
            ec2_configurations=[aws.batch.ComputeEnvironmentComputeResourcesEc2ConfigurationArgs(
                image_type="ECS_AL2023_NVIDIA")],
            tags={"Name": f"{lp}-worker"},
        ),
        opts=pulumi.ResourceOptions(ignore_changes=["computeResources.desiredVcpus"]),
    )

    job_queue = aws.batch.JobQueue(
        f"{name}-job-queue",
        name=f"{lp}-queue",
        state="ENABLED",
        priority=1,
        compute_environment_orders=[aws.batch.JobQueueComputeEnvironmentOrderArgs(
            order=1, compute_environment=compute_env.arn)],
        # Documented fix for jobs stuck RUNNABLE on InsufficientInstanceCapacity:
        # https://docs.aws.amazon.com/batch/latest/userguide/job_stuck_in_runnable_capacity.html
        job_state_time_limit_actions=[aws.batch.JobQueueJobStateTimeLimitActionArgs(
            action="CANCEL", max_time_seconds=capacity_wait_s,
            reason="CAPACITY:INSUFFICIENT_INSTANCE_CAPACITY", state="RUNNABLE")],
    )

    job_definition = aws.batch.JobDefinition(
        f"{name}-job-def",
        name=f"{lp}-worker",
        type="container",
        platform_capabilities=["EC2"],
        # 2 attempts: a worker lost with its instance is retried; its message
        # returns to the queue on its own.
        retry_strategy=aws.batch.JobDefinitionRetryStrategyArgs(attempts=2),
        # Long videos: one worker may run a multi-hour clip.
        timeout=aws.batch.JobDefinitionTimeoutArgs(attempt_duration_seconds=6 * 3600),
        container_properties=pulumi.Output.all(
            job_role.arn, execution_role.arn, queue.url, log_group.name,
        ).apply(lambda a: json.dumps({
            "image": image_uri,
            "command": ["python", "/opt/program/batch_worker.py"],
            # Fits every listed type: the smallest (xlarge) has 4 vCPU / 16 GiB.
            "resourceRequirements": [
                {"type": "GPU", "value": "1"},
                {"type": "VCPU", "value": "3"},
                {"type": "MEMORY", "value": "14000"},
            ],
            "jobRoleArn": a[0],
            "executionRoleArn": a[1],
            "environment": [
                {"name": "GPU_QUEUE_URL", "value": a[2]},
                # batch-output/lanes/<lane>.alive: Django fails a job over only
                # when its lane has shown no sign of life (memory/94).
                {"name": "GPU_LANE", "value": name},
                {"name": "SM_OUTPUT_BUCKET", "value": output_bucket},
                {"name": "IDLE_EXIT_S", "value": str(idle_exit_s)},
                # The SageMaker Model's env (infra/aws-sagemaker/__main__.py).
                {"name": "AWS_S3_BUCKET_RAW_VIDEOS", "value": raw_videos_bucket},
                {"name": "AWS_S3_BUCKET_PROCESSED", "value": processed_bucket},
                {"name": "AWS_S3_BUCKET_MODELS", "value": models_bucket},
                {"name": "AWS_S3_BUCKET_USER_CONFIGS", "value": user_configs_bucket},
                {"name": "AWS_REGION", "value": region},
                {"name": "AWS_DEFAULT_REGION", "value": region},
            ],
            "logConfiguration": {"logDriver": "awslogs", "options": {
                "awslogs-group": a[3], "awslogs-region": region,
                "awslogs-stream-prefix": name}},
        })),
    )

    aws.iam.RolePolicy(
        f"{name}-scaler-policy", role=scaler_role.id,
        policy=pulumi.Output.all(queue.arn, job_queue.arn, job_definition.arn).apply(
            lambda a: json.dumps({"Version": "2012-10-17", "Statement": [
                {"Effect": "Allow", "Action": ["sqs:GetQueueAttributes"], "Resource": a[0]},
                {"Effect": "Allow", "Action": ["batch:SubmitJob"],
                 "Resource": [a[1], a[2].rsplit(":", 1)[0] + "*"]},
                {"Effect": "Allow", "Action": ["batch:ListJobs"], "Resource": "*"},
            ]})))

    scaler = aws.lambda_.Function(
        f"{name}-scaler",
        name=f"{lp}-scaler",
        runtime="python3.12",
        handler="lambda_function.handler",
        role=scaler_role.arn,
        timeout=30,
        memory_size=128,
        code=pulumi.FileArchive("./scaler"),
        environment=aws.lambda_.FunctionEnvironmentArgs(variables={
            "GPU_QUEUE_URL": queue.url,
            "BATCH_JOB_QUEUE": job_queue.arn,
            "BATCH_JOB_DEFINITION": job_definition.arn,
            "MAX_WORKERS": str(spec["max_workers"]),
            "JOB_NAME": f"{lp}-worker",
            # One video per worker: they run 10 min to hours, so every queued
            # request is worth its own worker, up to MAX_WORKERS.
            "REQUESTS_PER_WORKER": "1",
        }),
    )
    aws.cloudwatch.LogGroup(f"{name}-scaler-logs", name=f"/aws/lambda/{lp}-scaler",
                            retention_in_days=14)

    aws.cloudwatch.EventTarget(f"{name}-request-to-scaler", rule=rule.name, arn=scaler.arn)
    aws.lambda_.Permission(f"{name}-scaler-from-requests", action="lambda:InvokeFunction",
                           function=scaler.name, principal="events.amazonaws.com",
                           source_arn=rule.arn)
    aws.cloudwatch.EventTarget(f"{name}-tick-to-scaler", rule=tick.name, arn=scaler.arn)
    aws.lambda_.Permission(f"{name}-scaler-from-tick", action="lambda:InvokeFunction",
                           function=scaler.name, principal="events.amazonaws.com",
                           source_arn=tick.arn)

    pulumi.export(f"{name}_queue_url", queue.url)
    pulumi.export(f"{name}_dlq_url", dlq.url)
    pulumi.export(f"{name}_job_queue", job_queue.name)
    pulumi.export(f"{name}_compute_environment", compute_env.name)
    pulumi.export(f"{name}_request_prefix", f"s3://{input_bucket}/{request_prefix}")


for lane_name, lane_spec in LANES.items():
    lane(lane_name, lane_spec)

pulumi.export("image_uri", image_uri)
pulumi.export("output_prefix", f"s3://{output_bucket}/batch-output/")
