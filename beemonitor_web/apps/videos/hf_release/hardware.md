# BeeMonitor hardware

The field unit that recorded these videos: a Raspberry Pi 4 and an Arducam 64 MP camera in a 3D-printed
case on a tripod. Ten steps, about an hour, no soldering. The core build costs about $257; battery and
solar power are optional.

| File | What it is |
|---|---|
| `BeeMonitor-Assembly-Manual.pdf` | The step-by-step assembly manual, with photos |
| `Bill_of_Parts.xlsx` | Every part, where to buy it, and its price |
| `enclosure/enclosure_body.stl` | Case base (part 2) |
| `enclosure/enclosure_lid.stl` | Case lid (part 3) |
| `enclosure/enclosure_tripod_connector.stl` | Tripod connector (part 4) |
| `enclosure/power_cable_connector.stl` | Power connector (part 5) |

The STL files print on a standard FDM printer. The unit's software (recording, upload, scheduling) is in
`hardware/` of the code under `code/`. The online version of the guide is at
[eai6.github.io/BeeMonitor/hardware](https://eai6.github.io/BeeMonitor/hardware/).

These files are from the code at {{REF}}, under the same licence as the code.
