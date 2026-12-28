# Fjord · a Metal scene study

![Alpine frame from scene 47](examples/alpine.png)

Swift sends a numbered frame and a clock to a Metal renderer. Three scenes explore how terrain, reflective surfaces and open water read under changing light. A separate CPU experiment shows how often an adaptive terrain grid needs repair after subdivision.

## Make a 12-frame proof

On macOS, use a Mac with a Metal device, the Swift compiler and FFmpeg with libx264 on your PATH. Run from the repository root. Pick an unused destination filename.

```sh
swiftc -O src/MetalCinemaEngine.swift -o fjord
./fjord --render 47 320 180 24 0.5 proof.mp4
./fjord --preview
```

The arguments are the scene number (47, 48 or 49), width, height, frames per second, duration in seconds and output path. Use even dimensions. The proof is a silent 320 × 180 clip at 24 fps lasting half a second. Preview generates eight 1280 × 720 PNGs across the three scenes in `posters/`. For a full sequence try `./fjord --render 49 1280 720 24 16 coast.mp4`.

## Where the adaptive grid spends its cells

```sh
./fjord --study
python3 test_study.py
```

The study starts with a synthetic 128-unit surface. It splits by distance and curvature, then revisits touching leaves until no pair differs by more than one level of depth. Corner contacts count. For the included camera at (1.5, 4) and maximum depth 7, the run used **736 leaves** against **16,384** cells at uniform depth. There were 230 initial splits and 15 balancing splits. Each split replaces one leaf with four, giving `1 + 3 × (230 + 15) = 736`. The histogram provides another independent check on coverage.

These counts describe a CPU partition. The [Metal scenes](shaders/hyperrealism_kernels.metal) shade pixels separately. Cell counts do not predict GPU speed or the absence of visible seams. The payload estimate assumes 48 bytes per leaf and excludes allocator overhead.
