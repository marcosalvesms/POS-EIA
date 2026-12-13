def normalize(value: float, minimum: float, maximum: float) -> float:
    """Normaliza um valor por min-max."""
    if maximum <= minimum:
        raise ValueError('maximum deve ser maior que minimum')
    return (value - minimum) / (maximum - minimum)
