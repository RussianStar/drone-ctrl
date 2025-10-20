# Mission Control & Ground Station Skeleton

This repository provides an implementation skeleton for a modular drone mission
stack that sits alongside iNav. It is intentionally light on hardware-specific
behaviour so that future work can focus on integrating real perception,
planning, and safety logic. The layout mirrors the design notes supplied in the
project brief:

```
drone/
  mission_control/        # Raspberry Pi companion computer logic
  ground_station/         # GPU-heavy perception and high-level guidance
tools/                    # Supporting notebooks and utilities
```

Key ideas behind this scaffold:

- **Clear seams** between perception, control, safety, and comms so each area
  can evolve independently.
- **Pure-Python abstractions** with minimal dependencies, keeping initial
  bring-up simple while documenting concrete MSP message identifiers and data
  expectations.
- **Test hooks** via stub transports and simulated MSP endpoints so unit and
  scenario tests have a home from day one.

Refer to the inline docstrings throughout `drone/mission_control` for details on
how individual components are expected to expand.

