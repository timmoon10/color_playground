# Experiments with colors

## Description

This is a collection of scripts and utilities for tinkering with color
spaces and color schemes.

Color spaces of interest:
- sRGB
- Linear sRGB
- HSV
- Oklab
- Oklch

## Roadmap

- [ ] `scripts/show_random_colors.sh`: Uniform-randomly sample a color
      space and display as a grid. For color spaces with
      non-representable colors (e.g. Oklab and Oklch), the random
      sampling must reject non-representable colors.
- [ ] `color_utilities`: Create a local Python module that holds
      utilities. These should be designed to be general so that they
      can be used in multiple scripts if needed.
- [ ] `scripts/show_color_space.sh`: Visualize a color space within a
      3D space. I'm not sure the best approach, but I propose
      animating a bunch of spheres along a 3D grid and letting the
      user use wasd controls to navigate around. Only representable
      colors are to be included in the visualization.
- [ ] `scripts/show_color_scheme.sh`: Visualize where a color scheme's
      colors live within a color space. This can use the same
      machinery as the color space visualization. Start off with a few
      famous color schemes, and more can be added as needed.
- [ ] `scripts/optimize_color_scheme.sh`: Create a simple statistical
      model for what color schemes the user likes. The training data
      will come from a comparison game: generate two color schemes,
      create two grids with colors randomly sampled from the schemes,
      and ask the user which grid they prefer. After the statistical
      model is trained, it will generate a few novel color schemes
      that the user is most likely to enjoy. There are many
      mathematical details that will need to be worked out
      (statistical model, how to train model with comparison results,
      to how efficiently generate color schemes to train model).
