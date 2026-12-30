import os

from paraview.simple import (
    AppendAttributes,
    Calculator,
    ColorBy,
    GetAnimationScene,
    GetColorTransferFunction,
    GetScalarBar,
    Glyph,
    Hide,
    OpenDataFile,
    Render,
    Show,
    Slice,
)


def open_sources(view, folder, file_names, hidden_names):
    """Opens the files of folder as sources at the last time step and shows them in view, except hidden_names.

    file_names: {source name: file name}. Returns the sources and their displays (both {source name: ...}) and the last time step.
    """
    sources = {name: OpenDataFile(os.path.join(folder, file_name), registrationName=name) for name, file_name in file_names.items()}
    scene = GetAnimationScene()
    scene.UpdateAnimationUsingDataTimeSteps()
    scene.PlayMode = "Snap To TimeSteps"
    last_time = scene.TimeKeeper.TimestepValues[-1]
    scene.AnimationTime = last_time
    displays = {name: Show(source, view) for name, source in sources.items()}
    for name in hidden_names:
        Hide(sources[name], view)
    return sources, displays, last_time


def value_range_over_time(source, name):
    """Lowest and highest value of the scalar array name of source over all its time steps."""
    ranges = []
    for time in source.TimestepValues:
        source.UpdatePipeline(time)
        ranges.append(source.PointData[name].GetRange())
    return [min(lowest for lowest, _ in ranges), max(highest for _, highest in ranges)]


def add_difference(first_source, second_source, first_name, second_name, name):
    """Source with the vector array name = second_name - first_name, of two sources on the same grid and time steps."""
    both = AppendAttributes(registrationName=f"{name}_inputs", Input=[first_source, second_source])
    return Calculator(registrationName=name, Input=both, ResultArrayName=name, Function=f"{second_name}-{first_name}")


def show_slice(view, source, name, origin, normal):
    """Slice of source through origin, perpendicular to normal, coloured by the magnitude of the vector array name, with its scalar bar.

    Returns the slice and its display.
    """
    plane = Slice(registrationName=f"{name}_slice", Input=source)
    plane.SliceType.Origin = origin
    plane.SliceType.Normal = normal
    plane_display = Show(plane, view)
    ColorBy(plane_display, ("POINTS", name, "Magnitude"))
    plane_display.SetScalarBarVisibility(view, True)
    return plane, plane_display


def set_color_scale(view, name, title, value_range, log_scale, bin_count, preset="Viridis"):
    """Colour scale (ParaView preset) of the array name on value_range (lowest, highest), titled title in its scalar bar in view.

    log_scale: logarithmic instead of linear. bin_count: number of discrete colours, None for a continuous scale. Returns the scalar bar.
    """
    color_map = GetColorTransferFunction(name)
    color_map.ApplyPreset(preset, True)
    color_map.AutomaticRescaleRangeMode = "Never"
    color_map.RescaleTransferFunction(*value_range)
    if log_scale:
        color_map.MapControlPointsToLogSpace()
        color_map.UseLogScale = 1
    if bin_count is not None:
        color_map.Discretize = 1
        color_map.NumberOfTableValues = bin_count
    scalar_bar = GetScalarBar(color_map, view)
    scalar_bar.Title = title
    scalar_bar.ComponentTitle = ""
    return scalar_bar


def add_arrows(view, source, name, scale_array_name, scale_factor, maximum_sample_count):
    """White arrows along the vector array name of source, at about maximum_sample_count points spread in its volume.

    scale_array_name: array whose magnitude scales the arrows, or "No scale array" for arrows of equal length. scale_factor: length of an arrow of unit scale. Returns the arrows display.
    """
    arrows = Glyph(registrationName=f"{name}_arrows", Input=source, GlyphType="Arrow")
    arrows.OrientationArray = ["POINTS", name]
    arrows.ScaleArray = ["POINTS", scale_array_name]
    arrows.GlyphMode = "Uniform Spatial Distribution (Bounds Based)"
    arrows.MaximumNumberOfSamplePoints = maximum_sample_count
    arrows.ScaleFactor = scale_factor
    arrows_display = Show(arrows, view)
    arrows_display.ColorArrayName = ["POINTS", ""]
    arrows_display.AmbientColor = arrows_display.DiffuseColor = [1.0, 1.0, 1.0]
    return arrows_display


def label_axes(view):
    """Axes with ticks, titled x, y, z in km."""
    view.AxesGrid.Visibility = 1
    view.AxesGrid.XTitle, view.AxesGrid.YTitle, view.AxesGrid.ZTitle = "x (km)", "y (km)", "z (km)"
    for axis in "XYZ":
        setattr(view.AxesGrid, f"{axis}TitleFontSize", 16)
        setattr(view.AxesGrid, f"{axis}LabelFontSize", 14)


def set_camera(view, focal_point, position):
    """Looks at focal_point from position with z up, and fits the scene in view."""
    Render(view)
    view.CameraFocalPoint = focal_point
    view.CameraPosition = position
    view.CameraViewUp = [0, 0, 1]
    view.ResetCamera(False)
    Render(view)
