"""Named color schemes."""

# Each entry: display_name, list of hex colors.
_SCHEMES: dict[str, tuple[str, list[str]]] = {
    "solarized-dark": ("Solarized Dark", [
        "#002b36", "#073642", "#586e75", "#657b83",
        "#839496", "#93a1a1", "#eee8d5", "#fdf6e3",
        "#b58900", "#cb4b16", "#dc322f", "#d33682",
        "#6c71c4", "#268bd2", "#2aa198", "#859900",
    ]),
    "dracula": ("Dracula", [
        "#282a36", "#44475a", "#f8f8f2", "#6272a4",
        "#8be9fd", "#50fa7b", "#ffb86c", "#ff79c6",
        "#bd93f9", "#ff5555", "#f1fa8c",
    ]),
    "nord": ("Nord", [
        "#2e3440", "#3b4252", "#434c5e", "#4c566a",
        "#d8dee9", "#e5e9f0", "#eceff4",
        "#8fbcbb", "#88c0d0", "#81a1c1", "#5e81ac",
        "#bf616a", "#d08770", "#ebcb8b", "#a3be8c", "#b48ead",
    ]),
    "gruvbox-dark": ("Gruvbox Dark", [
        "#282828", "#cc241d", "#98971a", "#d79921",
        "#458588", "#b16286", "#689d6a", "#a89984",
        "#928374", "#fb4934", "#b8bb26", "#fabd2f",
        "#83a598", "#d3869b", "#8ec07c", "#ebdbb2",
    ]),
    "monokai": ("Monokai", [
        "#272822", "#75715e", "#f8f8f2",
        "#f92672", "#fd971f", "#e6db74",
        "#a6e22e", "#66d9e8", "#ae81ff",
    ]),
    "google": ("Google", [
        "#4285f4", "#ea4335", "#fbbc05", "#34a853",
    ]),
    "us-flag": ("US Flag", [
        "#b22234", "#ffffff", "#3c3b6e",
    ]),
    "uk-flag": ("UK Flag", [
        "#c8102e", "#ffffff", "#012169",
    ]),
    "nvidia": ("NVIDIA", [
        "#76b900", "#000000", "#ffffff",
    ]),
}


def get_color_scheme(name: str) -> dict:
    """Return a color scheme by name.

    Args:
        name: Scheme identifier (e.g. 'dracula', 'nord').

    Returns:
        dict with:
            'name':   display name string
            'colors': list of hex color strings (e.g. '#ff0000')

    Raises:
        ValueError: If the scheme name is not recognized.
    """
    if name not in _SCHEMES:
        known = ", ".join(sorted(_SCHEMES))
        raise ValueError(f"Unknown color scheme: {name!r}. Known schemes: {known}")
    display_name, colors = _SCHEMES[name]
    return {"name": display_name, "colors": list(colors)}


def list_schemes() -> list[str]:
    """Return a sorted list of available scheme names."""
    return sorted(_SCHEMES)
