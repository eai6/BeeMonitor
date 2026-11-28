# BeeMonitor hardware

The field unit: a Raspberry Pi and a camera in a 3D-printed case on a tripod. The unit has been updated
since the 2024 season that recorded these videos. The case and the camera module are the same; the
energy module (how the unit is powered) has changed, and the current unit is cheaper and easier to set
up in the field.

| File | What it is |
|---|---|
| `enclosure/enclosure_body.stl` | Case base (part 2), both versions |
| `enclosure/enclosure_lid.stl` | Case lid (part 3), both versions |
| `enclosure/enclosure_tripod_connector.stl` | Tripod connector (part 4), both versions |
| `enclosure/power_cable_connector.stl` | Power connector (part 5), both versions |
| `2024_paper_unit/Bill_of_Parts.xlsx` | Every part of the 2024 unit used in the paper, where it was bought and its price |
| `current_unit/BeeMonitor-Assembly-Manual.pdf` | The current unit: step-by-step assembly with photos, its parts list and prices (about $257 for the core build; battery and solar power optional) |

The STL files print on a standard FDM printer. The online guide is
[eai6.github.io/BeeMonitor/hardware](https://eai6.github.io/BeeMonitor/hardware/). The unit's software
(recording, upload, scheduling) is in `hardware/` of the code under `code/`.

These files are from the code at {{REF}}, under the same licence as the code (AGPL-3.0).
