# BeeMonitor hardware

The field unit: a Raspberry Pi and a camera in a 3D-printed case on a tripod. It has changed since the
2024 season that recorded these videos, so both versions are here.

## `2024_paper_unit/`: the unit that recorded these videos

A Raspberry Pi 4 with a Witty Pi 4 (power management and clock), the Raspberry Pi HQ Camera (IMX477,
12.3 MP, with its lens), and the 2024 energy module: a 100 W solar kit and a 30 Ah LiFePO4 battery.
About $631 in all, plus the 3D-printed case.

| File | What it is |
|---|---|
| `Bill_of_Parts.csv` | Every part, its module, where it was bought and its price |
| `enclosure/enclosure_body.stl`, `enclosure_lid.stl` | The case for the Pi camera |
| `enclosure/enclosure_tripod_connector.stl`, `power_cable_connector.stl` | Tripod and power connectors |

## `current_unit/`: the unit to build today

The Arducam 64 MP camera, a case redesigned for it (and to survive falls), and a new energy module. It is
cheaper and easier to set up in the field: ten steps, about an hour, no soldering, about $257 for the core
build (battery and solar power are optional).

| File | What it is |
|---|---|
| `BeeMonitor-Assembly-Manual.pdf` | Step-by-step assembly with photos, the parts list and prices |
| `enclosure/enclosure_body.stl` | Case base (part 2) |
| `enclosure/enclosure_lid.stl` | Case lid (part 3) |
| `enclosure/enclosure_tripod_connector.stl` | Tripod connector (part 4), the same as in 2024 |
| `enclosure/power_cable_connector.stl` | Power connector (part 5), the same as in 2024 |

The STL files print on a standard FDM printer. The online guide is
[eai6.github.io/BeeMonitor/hardware](https://eai6.github.io/BeeMonitor/hardware/). The unit's software
(recording, upload, scheduling) is in `hardware/` of the code under `code/`.

These files are from the code at {{REF}} (the 2024 case from its first commit), under the same licence
as the code (AGPL-3.0).
