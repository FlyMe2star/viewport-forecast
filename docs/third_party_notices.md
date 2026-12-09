# Third-Party Notices

This repository contains clean-room reimplementations of published third-party methods for academic benchmarking. All code written in this repository remains under the repository license while acknowledging the upstream works below.

## MANSY (`ViewportTransformerMTIO` / `mansy_mtio`)

- **Reference paper**: Duo Wu, Panlong Wu, Miao Zhang, and Fangxin Wang, *"MANSY: Generalizing Neural Adaptive Immersive Video Streaming With Ensemble and Representation Learning"*, *IEEE Transactions on Mobile Computing* (TMC), Vol. 24, No. 3, pp. 1654–1668, 2025 (arXiv:`2311.06812`, DOI:`10.1109/TMC.2024.3487175`).
- **Official reference repository**: `https://github.com/duowuyms/MANSY_ImmersiveVideoStreaming` (`viewport_prediction/models/mtio.py`, `viewport_prediction/models/customized_transformer.py`).
- **Upstream license**: MIT License (`Copyright (c) 2023 MANSY Project`).
- **Reimplementation scope (`src/vpf/mansy_mtio.py`)**: Clean-room PyTorch reimplementation written from scratch without copying upstream repository files or external RL/config frameworks (`munch`, `tianshou`, `gym`). Preserves the published MTIO implicit ensemble (`num_head=3`, `repeat_prob=0.5`), Informer-style `DistillLayer` encoder-decoder Transformer (Zhou et al., arXiv:`2012.07436`), and MIMO training scheme (Havasi et al., arXiv:`2010.06610`), while adding single-pass encoder memory caching at inference, non-periodic colatitude `v` error, and seam-safe extrinsic spherical mean head ensembling on S^2.

```text
MIT License

Copyright (c) 2023 MANSY Project

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
