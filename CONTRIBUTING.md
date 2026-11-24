# Contributing

Bug reports, questions and suggestions are welcome as GitHub issues. Please include the command line, the output
printed by lucky-moon, and the SER header (frames, size, bit depth, colour) of the video; a short clip that shows the
problem helps a lot.

Pull requests: keep the dependencies to NumPy, SciPy and tifffile, and add a test (`tests/`, synthetic data) for
any change of behaviour. Run `pytest tests` before submitting.
