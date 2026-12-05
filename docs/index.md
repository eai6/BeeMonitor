# BeeMonitor

**Open-source hardware and an open-source analysis platform for studying pollinator behaviour from video.**

![A BeeMonitor unit](assets/beemonitor_hardware.png)

BeeMonitor started as a camera trap for bee hotels. It is now a general system: video of insects from a
BeeMonitor unit or any other camera, analysed with computer-vision pipelines you build from blocks —
detect, track, identify species and individuals, and measure behaviour.

## Start here

<div class="grid cards" markdown>

- **[Get started](get-started.md)**: get video in, run a pipeline, read the results.
- **[Build a unit](hardware/index.md)**: parts, costs and ten assembly steps, with a printable manual.
- **[Use the platform](platform/index.md)**: devices, videos, pipelines, annotation, API.

</div>

Everything (the hardware, device software, platform, analysis code and these docs) is open source under
AGPLv3 on [GitHub](https://github.com/eai6/BeeMonitor). See [About](about.md) to cite it or contribute.

## Accuracy

Validated on bee hotels: 147 hand-reviewed clips (24.4 h) from two field sites in 2024, in which a reviewer
checked every exit and entry the pipeline found and added the ones it missed
([preprint](https://www.biorxiv.org/content/10.64898/2026.07.10.737879v1)).

| Measure | Precision | Recall | n |
|---|---|---|---|
| Exits | 0.91 | 0.98 | 1,196 |
| Entries | 0.91 | 0.97 | 1,189 |
| Foraging trips | 0.83 | 0.95 | 825 |

n is the number of exits, entries or trips in the reviewed clips. The insect detector scores mAP50 0.978 on
its validation frames. The videos, the review tables and the code that computes these numbers are on
[Hugging Face](https://huggingface.co/datasets/eai6/beemonitor-2024).

## Acknowledgements

NSF Research Traineeship Program (INSECT NET, Grant 2243979) · USDA NIFA Hatch and Smith-Lever
Appropriations (PEN04943, PEN08801) · Penn State Joan Luerssen Faculty Enhancement Fund.
