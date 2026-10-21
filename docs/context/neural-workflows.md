# Context: neural training and inference

Inspect benchmark splits, normalization, input/output representations, model architecture, training/inference scripts and checkpoint schema. The source plan favors a PyTorch/DeepONet route, but installation and actual compatibility must be checked before selecting versions. Do not install every neural framework.

Separate operator mapping, implementation, model/training state, inference output and PDE Solution. Reuse a suitable existing implementation where justified; checkpoint configuration/normalization and optimizer state have different purposes.

Training references are permitted on the training split. Fit normalization on permitted training data. Model selection uses validation; reliability thresholds use a declared independent calibration subset; final ID/OOD tests remain held out. Never feed final reference errors into inference or policy. See [evidence guidance](experiments-and-evidence.md).

Test one small training/inference path, shape handling, finite outputs, save/load consistency and independently loaded evaluation. Record all seeds, split/model identities and normalization. GPU performance needs synchronized wall time, optimizer/transfer overhead and peak memory, not just iteration counts. A deterministic stub tests contracts and must not be reported as a trained neural baseline.
