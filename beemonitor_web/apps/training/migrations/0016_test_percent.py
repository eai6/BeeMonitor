from django.db import migrations, models


def no_test_set_before(apps, schema_editor):
    """Jobs trained before this field had no test set: 0%, not the new default."""
    apps.get_model("training", "TrainingJob").objects.update(test_percent=0)


class Migration(migrations.Migration):

    dependencies = [
        ('training', '0015_event_classifier'),
    ]

    operations = [
        migrations.AddField(
            model_name='trainingjob',
            name='test_percent',
            field=models.IntegerField(default=10, help_text='Percent of frames held out as a test set, by clip (apps/training/splits.py): never trained on, scored once with best.pt after training.'),
        ),
        migrations.RunPython(no_test_set_before, migrations.RunPython.noop),
    ]
