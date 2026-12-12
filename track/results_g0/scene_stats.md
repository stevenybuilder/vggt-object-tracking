# G0: what the simulated clips look like next to HOT3D (frames 1..49)

| arm | clips | object px in model input: median (p10) | equivalent square side (px) | hand coverage median / mean | forearm coverage max | true turn median (deg) | camera distance median (m) | max deviation from the HOT3D twin's true rotation (deg) |
|---|---|---|---|---|---|---|---|---|
| A control (current sim) | 30 | 6861 (2959) | 82.8 | 0.185 / 0.242 | 0.000 | 74.1 | 0.500 | - |
| B + small object | 30 | 2478 (952) | 49.8 | 0.184 / 0.246 | 0.000 | 74.1 | 0.328 | - |
| C + HOT3D turns | 30 | 2516 (1047) | 50.2 | 0.007 / 0.096 | 1.000 | 33.5 | 0.326 | 0.000000 |
| D + moving head camera | 30 | 2656 (1073) | 51.5 | 0.009 / 0.105 | 1.000 | 33.5 | 0.335 | 0.000000 |
| E + real background | 30 | 2656 (1073) | 51.5 | 0.009 / 0.105 | 1.000 | 33.5 | 0.335 | 0.000000 |
| HOT3D (83 tracks) | 83 | 2272 (1096) | 47.7 | 0.042 / 0.091 | - | 34.6 | - | - |
