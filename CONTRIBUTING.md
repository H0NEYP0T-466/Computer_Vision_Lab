# 🤝 Contributing to Computer Vision Lab

## Report a problem or suggest a change

Use the [issue forms](https://github.com/H0NEYP0T-466/Computer_Vision_Lab/issues/new/choose). For bugs, identify the lab, file and cell, including whether you used the FIXED notebook. List the dataset, package versions, accelerator, steps and expected result. Remove credentials and private images from logs. For feature requests, explain the learning goal and the smallest example that would demonstrate it.

## Submit a change

1. Fork the repository, clone your fork and create a branch with `git switch -c fix/lab-8-tracking`.
2. Follow the [setup guide](README.md#installation). Keep changes within the affected lab. Follow PEP 8, use descriptive names and document image dimensions, channel order and pixel ranges where they matter.
3. Check changed scripts with `python -m compileall -q "LAB 8"` (substitute the affected folder) and run `git diff --check`. The project has no configured linter.
4. Run the affected script or restart the notebook kernel and run all cells. Record the seed, input and metric or attach a before-and-after figure. Add a small regression check for a bug fix.
5. Update the README index, dependencies and relevant figures. Keep original submissions available. Exclude credentials, private data and unnecessary model checkpoints.
6. Commit the change, push your branch and open a pull request against `master`. Link the issue and describe what you tested, including any skipped GPU runs.

Follow the [Code of Conduct](CODE_OF_CONDUCT.md). Report vulnerabilities through the [security policy](SECURITY.md).
