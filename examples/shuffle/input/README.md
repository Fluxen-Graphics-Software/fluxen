# Shuffle input fixtures

`primary-001.png` and `secondary-001.png` are deterministic 320x180 RGBA fixtures used by the
GPU Shuffle graph example. Their channel patterns are intentionally different so the verifier can
prove that the output red channel comes from secondary blue, green and alpha come from primary
alpha, and blue is the black constant. Run `python3 examples/shuffle/generate_fixture.py` from the
workspace root to recreate both images.
