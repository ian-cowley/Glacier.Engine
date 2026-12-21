# Contributing to Glacier.Engine

Thank you for contributing to Glacier.Engine.

## Getting Started

- CMake `>= 3.22`, GCC `>= 13` or Clang `>= 17` (C++20)
- Vulkan SDK / `vulkan-headers`, `vulkan-loader`, and `glslc` (`shaderc`)
- Python 3.10+ for tooling tests

Build and test locally:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSTRIX_NATIVE_ZNVER5=OFF
cmake --build build -j
ctest --test-dir build --output-on-failure -E test_simd_parity
python3 -m unittest discover -s tools -p "test_*.py" -v
```

## Development Workflow

1. Fork the repository on GitHub.
2. Create a feature branch from `main` (`fix/<slug>`, `feat/<slug>`, or `docs/<slug>`).
3. Run the local build and test commands above before opening a Pull Request.
4. Never commit API keys, tokens, `.env` files, or personal local paths.

## Code Standards

- Keep hot paths allocation-free and deterministic.
- Match existing C ABI (`include/strix/strix_api.h`) layout and `static_assert` invariants.
- Add unit tests under `tests/` or `tools/` for every bug fix or new feature.

## Pull Request Process

1. Open an issue describing the bug or enhancement.
2. Reference the issue in your Pull Request (`Fixes #<number>` or `Closes #<number>`).
3. Verify all GitHub Actions checks pass cleanly.

## License

By contributing, you agree that your contributions are licensed under the MIT License (`LICENSE`).
