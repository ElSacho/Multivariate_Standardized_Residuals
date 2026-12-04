# Third-party code

`moc/` is the `moc` package of Dheur et al. (2025), *A Unified Comparative Study with
Generalized Conformity Scores for Multi-Output Conformal Regression*, copied from
<https://github.com/Vekteur/multi-output-conformal-regression>
(commit `6d40a669492ef1c7860568315796a99a895d9548`), under its MIT license (`moc/LICENSE`).
It is used unchanged.

The experiments use its MQF2 conditional density model (`moc.models.mqf2`) and its conformity
scores for HPD, PCP, L-CP and C-PCP (`moc.conformal.conformalizers`). The training loop, the
conformal quantile and the volume of the sections for revealed outputs are those of
`experiments/methods/density.py`, so that every method is trained, calibrated and evaluated in
the same way.
