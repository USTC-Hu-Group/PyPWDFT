## Note on Reproducibility and Version Differences

The version of **PyPWDFT** used in the original manuscript corresponds to an earlier implementation of the code. Since PyPWDFT is still under active development, the latest version has been updated and optimized in several aspects. To ensure consistency with the results reported in the manuscript and to support reproducibility, the version tested in the paper is still provided together with this repository.

Compared with the version used in the manuscript, the newer version of PyPWDFT includes several improvements, including:

- a `pyproject.toml` file with more detailed information on required dependencies and their versions;
- optimizations of several computational workflows;
- improvements in the hybrid-functional calculation workflow, such as avoiding repeated creation of identical arrays;
- improved management of temporary variables and output variables.

Because the hybrid-functional calculation workflow has been modified relative to the version tested in the manuscript, the final peak memory usage may differ from the values reported in the paper. However, when atomic forces are not computed, the memory usage is nearly the same as that of the manuscript-tested version.

Please also note that, when using the newer version of PyPWDFT, the `cpfree` parameter should be changed from `1` to `2`.

The newer version of PyPWDFT is available at:

https://github.com/Lottery99/PyPWDFT-v0.1.0
