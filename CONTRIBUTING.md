# Contributing to Multimodal Fusion for Remote Sensing

Thank you for your interest in contributing! This document outlines how to contribute to the project.

## Getting Started

1. **Fork** this repository
2. **Clone** your fork: `git clone https://github.com/YOUR_USERNAME/multimodal-fusion-remote-sensing.git`
3. **Create a branch** for your feature: `git checkout -b feature/my-feature`
4. **Make changes** and test them
5. **Commit** with clear messages: `git commit -m "Add: new modality support"`
6. **Push** to your fork: `git push origin feature/my-feature`
7. **Submit a pull request** (PR)

## PR Guidelines

- Keep PRs focused on a single feature or fix
- Update [DATASET.md](docs/DATASET.md) if you change pipeline stages or data specifications
- Add tests or validation examples where applicable
- Update README.md if you add new usage patterns
- Use descriptive commit messages

## Areas for Contribution

### High Priority
- [ ] Additional modalities (thermal, SAR backscatter)
- [ ] Expanded quotas (scale to 50K+ examples)
- [ ] Fine-tuning recipes and evaluation scripts
- [ ] Benchmark metrics (CLIP score, image-text alignment)

### Medium Priority
- [ ] Documentation (architecture guide, troubleshooting)
- [ ] Visualization tools (data explorer, shard inspector)
- [ ] Validation tools (JSONL checker, image integrity)

### Low Priority
- [ ] Performance optimizations
- [ ] Code cleanup and refactoring
- [ ] Example notebooks

## Data Quality Standards

When adding new modalities or folders:
1. **Verify** the HF dataset path exists
2. **Sample** 10-50 records manually
3. **Check** for duplicates (image hash collisions)
4. **Document** any schema quirks or inconsistencies
5. **Update** DATASET.md with folder details

## Code Style

- Use `snake_case` for functions and variables
- Add docstrings to major functions
- Keep lines under 100 characters where reasonable
- Use type hints where helpful (not strictly required)

## Reporting Issues

Use GitHub Issues to report:
- Bugs (with reproducible steps)
- Data quality problems
- Documentation gaps
- Feature requests

---

Thank you for helping improve the dataset!
