# Deep Learning-Based Reverse Engineering

This chapter demonstrates two deep-learning applications for reverse
engineering: function-boundary identification and function-signature recovery.

## Function-Boundary Identification

[`FunBoundary`](FunBoundary/) contains the runnable CS 440 final-project
demonstration. It uses the bundled pretrained
[PalmTree](https://github.com/palmtreemodel/PalmTree) model to embed assembly
instructions and a bidirectional LSTM to label function boundaries.

The directory includes dependency versions, setup and execution instructions,
a fixed-seed demonstration dataset generator, automated tests, saved metrics,
and clear limitations. See its README for the complete workflow.

## Function-Signature Recovery

`FunSignature` remains a Git submodule pinned to the original
[EKLAVYA](https://github.com/shensq04/EKLAVYA) research repository. Clone with
`--recurse-submodules`, or run `git submodule update --init`, to retrieve it.


