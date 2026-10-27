# MotionForge Licensing Policy

MotionForge is distributed under two alternative licensing paths:

1. the GNU General Public License version 3 or any later version in `LICENSE`; or
2. a separate commercial license in `LICENSE-COMMERCIAL.md`, subject to a signed agreement with
   the copyright holder.

The Cargo metadata uses the SPDX identifier `GPL-3.0-or-later`. The commercial license is a
non-standard private agreement and therefore is documented in the repository rather than
represented as a second SPDX identifier in the package manifest. The current commercial template
provides a worldwide, non-exclusive, twelve-month subscription for EUR 2,000, accepted through a
private order form or an authorized email confirmation followed by payment of an invoice that
references the agreement. Order forms are prepared and exchanged privately for each customer and
are not stored in the public repository.

The GPL grant is worldwide. The English text in `LICENSE` is the controlling license text; any
translation or explanatory summary is informational only.

## Copyright ownership

The current copyright holder is Levchishin Leonid. Commercial licensing inquiries should be sent
to <leonidwastaken@gmail.com>. The copyright holder may offer the same code under both licensing
paths because the GPL grant is non-exclusive and does not remove the copyright holder's ability to
grant separate permissions.

Before accepting third-party code into a commercially relicensable component, MotionForge must
obtain a written copyright assignment or a contributor agreement that expressly permits
commercial relicensing. A GPL-only contribution does not, by itself, give the project the right
to relicense that contribution under proprietary terms.

## Scope and limitations

The commercial license is an alternative grant, not an additional restriction on GPL recipients.
Anyone who receives the code under GPLv3-or-later retains the rights and obligations of the
applicable GPL version; those rights cannot later be withdrawn for that copy.

GPLv3-or-later is intentionally used for the initial public release. It requires distributed modified
versions and combined works covered by the GPL to preserve the corresponding source and GPL
freedoms. It does not generally require source disclosure for software used privately or only on
an operator's server. If server-side copyleft becomes a product requirement, AGPLv3 should be
evaluated separately before changing the public license.

This document is a project policy, not legal advice. A lawyer should review the commercial
agreement, contributor terms, and any employment or third-party IP constraints before public
release or accepting outside contributions.

## Optional ONNX Runtime integration

The `onnx` feature uses the `ort` Rust wrapper, which is MIT OR Apache-2.0 licensed, and loads
the ONNX Runtime shared library dynamically. MotionForge does not redistribute ONNX Runtime
binaries, model weights, execution-provider plugins, or training datasets. Users must obtain and
license those artifacts separately, including any CUDA, TensorRT, DirectML, CoreML, OpenVINO, or
WebGPU provider dependencies required by their deployment.

The feature is configured with `default-features = false` and `load-dynamic`; normal Cargo builds
therefore do not download or bundle an ONNX Runtime binary. `ORT_DYLIB_PATH` or the
MotionForge-owned runtime path configuration must point to a user-provided compatible runtime.
The `ort` dependency is an adapter implementation detail and no `ort` type or error is part of the
MotionForge facade.
