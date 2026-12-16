# Submission: random_sequence

- Author: random_sequence
- Contributors: Vatsal Shah
- Submitted (UTC): 2026-10-04-231534

## Description

Fixed orthonormal SSN basis (K=256, FFN=10096); 8-bit forward coordinates, stochastic 4-bit backward coordinates, exact label IDs. n=1 on 8 H100 GPUs. Final loss 3.25973 at 6500 steps; earliest qualifying validation 6150 steps (loss 3.27540). WAN steady 13.87403s/step, 396.0 bytes/token; three consecutive 10-step windows within 1%, warm-up excluded. Rule 5 score T=85325.3s. 203,753,984 parameters. Both original source-embedded logs included; all 13 frozen regions unchanged.
