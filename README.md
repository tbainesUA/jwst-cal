# jwst-cal

A personal scientific Python library for JWST instrument characterization, calibration, data analysis, and algorithm development.

## Overview

`jwst-cal` is a personal research, development, and learning library supporting my work as an astronomical instrument scientist on the James Webb Space Telescope (JWST) mission.

The library serves three primary purposes:

- **Scientific toolkit:** Consolidate reusable scientific algorithms, analytical methods, and computational tools developed through my instrument calibration and characterization activities.
- **Research foundation:** Provide shared functionality for individual scientific investigations and technical projects maintained in separate repositories.
- **Learning and experimentation:** Provide an environment for exploring scientific concepts, numerical methods, statistical techniques, computational algorithms, and software engineering practices.

Development primarily focuses on NIRISS and its Single Object Slitless Spectroscopy (SOSS) observing mode. The library evolves alongside my scientific interests, technical responsibilities, and intellectual development.

## Scientific Scope

The library encompasses areas such as:

- Observation acquisition and data management.
- Detector characterization and noise analysis.
- Spectroscopic characterization and calibration.
- Background characterization and modeling.
- Instrument performance monitoring.
- Statistical and numerical methods.
- Scientific algorithm development.
- Numerical validation and computational benchmarking.

## Learning and Experimentation

Beyond its practical scientific applications, `jwst-cal` serves as a personal learning environment for developing a deeper understanding of astronomical instrumentation, applied mathematics, statistics, computer science, and scientific computing.

This includes opportunities to:

- Explore the mathematical and scientific foundations of existing algorithms.
- Implement methods from first principles to strengthen conceptual understanding.
- Investigate alternative scientific and computational approaches.
- Experiment with data structures, algorithms, and numerical optimization.
- Develop better software architecture, testing, and verification practices.
- Evaluate new computational technologies and methodologies.

Not every implementation is intended to become production-ready software. Experimental implementations may exist for educational purposes, exploratory investigations, or comparative assessments.

The objective is not simply to develop working software, but to strengthen my ability to understand, formulate, implement, and critically evaluate scientific and computational methods independently.

## Research Projects

Individual scientific investigations and calibration projects are maintained in separate repositories that may utilize and contribute to the development of `jwst-cal`.

These projects may include:

- Spectral trace and wavelength calibration.
- Background characterization and modeling.
- Detector characterization and noise analysis.
- Time-dependent sensitivity monitoring.
- Spectral extraction and algorithm development.
- Instrument performance and anomaly investigations.

Project-specific workflows, notebooks, experimental methodologies, results, and technical documentation are maintained within their respective repositories. Reusable scientific algorithms and computational methods are consolidated within `jwst-cal` where appropriate.

Project repositories will be linked here as they become available and where public distribution is permitted.

## Design Philosophy

Development is guided by the following principles:

- **Scientific rigor:** Prioritize physically meaningful and numerically validated results.
- **Simplicity:** Favor readable, maintainable implementations over unnecessary abstraction.
- **Modularity:** Organize functionality according to scientific and computational responsibilities.
- **NumPy-first computation:** Separate numerical algorithms from data representation and instrument-specific interfaces.
- **Reusability:** Develop reusable scientific components rather than isolated analysis scripts.
- **Computational efficiency:** Improve numerical performance and scalability without compromising scientific accuracy.
- **Intellectual curiosity:** Encourage experimentation, independent reasoning, and exploration of alternative approaches.
- **Continuous improvement:** Refine scientific understanding and software quality as knowledge and experience develop.

These principles guide development but are not intended to restrict exploratory work or experimentation.

## Installation

The library can be installed from the source repository using `uv`:

```bash
git clone git@github.com:tbainesUA/jwst-cal.git
cd jwst-cal
uv sync
```

## Development Status and Availability

This is a personal, actively evolving research library rather than an officially supported JWST software product. Its functionality, architecture, and interfaces may change without notice.

The repository may contain established scientific utilities, experimental algorithms, educational implementations, and work in progress at varying levels of maturity and validation.

Some functionality may depend on internal repositories, calibration datasets, or institutional resources that are not publicly distributed. Consequently, not all functionality may be independently executable or reproducible using the publicly available source code alone.

Others are welcome to use or adapt the available code subject to the applicable licensing terms. However, external user support, compatibility guarantees, and formal releases are not primary development objectives.

## Disclaimer

This repository is maintained in a personal capacity and does not represent an official software product, calibration methodology, or position of STScI, NASA, or the JWST mission.
