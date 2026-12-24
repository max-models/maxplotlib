"""The data of a subplot with ``xshift``, ``yshift``, ``xscale`` or ``yscale`` as drawn.

Every backend draws the entries :meth:`Move.line` returns, so all of them have a plot at the
same place.
"""

import numpy as np

from maxplotlib.subfigure.error_bars import LIMITS


def split_datasets(values):
    """The data of each box, violin or row of events, split as Matplotlib does.

    A flat list or a 1-D array is one dataset, a 2-D array has one per column,
    and a list of lists one per entry.
    """
    if isinstance(values, np.ndarray) and values.ndim == 2:
        return [np.asarray(column, dtype=float) for column in values.T]
    if len(values) and np.ndim(values[0]) > 0:
        return [np.asarray(entry, dtype=float).reshape(-1) for entry in values]
    return [np.asarray(values, dtype=float)]


def box_positions(kwargs, count):
    """The places of boxes or violins, 1, 2, ... unless given."""
    positions = kwargs.get("positions")
    if positions is None:
        return np.arange(1, count + 1)
    if len(positions) != count:
        raise ValueError(f"{len(positions)} positions for {count} datasets")
    return np.asarray(positions)


def box_widths(positions):
    """The width Matplotlib gives to boxes at these positions."""
    return np.clip(0.15 * np.ptp(positions), 0.15, 0.5)


def is_horizontal(kwargs):
    """Whether boxes or violins lie along the x axis."""
    if kwargs.get("vert") is not None:
        return not kwargs["vert"]
    return kwargs.get("orientation", "vertical") == "horizontal"


def image_extent(kwargs, shape):
    """Left, right, bottom and top of an image with this shape, as in Matplotlib."""
    if kwargs.get("extent") is not None:
        return kwargs["extent"]
    rows, columns = shape[:2]
    bottom, top = rows - 0.5, -0.5
    if kwargs.get("origin", "upper") != "upper":
        bottom, top = top, bottom
    return -0.5, columns - 0.5, bottom, top


class _Axis:
    """The shift and scale of one axis; without them, values stay as they are.

    That keeps data that are no numbers, such as dates and categories, drawable.
    """

    def __init__(self, shift, scale):
        self.scale = scale
        self.shift = shift
        self.is_moved = shift != 0 or scale != 1

    def place(self, values):
        """Positions as drawn."""
        if values is None or not self.is_moved:
            return values
        return (np.asanyarray(values) + self.shift) * self.scale

    def length(self, values):
        """Distances as drawn, with their sign."""
        if values is None or self.scale == 1:
            return values
        return np.asanyarray(values) * self.scale

    def size(self, values):
        """Distances without a sign as drawn, such as widths."""
        if values is None or self.scale == 1:
            return values
        return np.asanyarray(values) * abs(self.scale)

    def errors(self, values):
        """Error bars as drawn; a negative scale swaps the lower and the upper ones."""
        values = self.size(values)
        if self.scale < 0 and np.ndim(values) == 2:
            values = values[::-1]
        return values

    def datasets(self, values):
        """Positions in one or more datasets as drawn."""
        if not self.is_moved:
            return values
        if (
            not isinstance(values, np.ndarray)
            and np.iterable(values)
            and any(np.iterable(entry) for entry in values)
        ):
            return [self.place(entry) for entry in values]
        return self.place(values)


class Move:
    """Shift, then scale the data of a subplot."""

    @staticmethod
    def _update(entry, change, *names):
        for name in names:
            if entry.get(name) is not None:
                entry[name] = change(entry[name])

    # --- points and lines ---------------------------------------------------------

    def _plot(self, line, kwargs):
        self._update(line, self.x.place, "x")
        self._update(line, self.y.place, "y")

    _scatter = _step = _contour = _contourf = _pcolormesh = _plot
    _pcolor = _pcolorfast = _plot

    # --- images, triangles and vectors --------------------------------------------------

    def _move_extent(self, kwargs):
        if kwargs.get("extent") is not None:
            left, right, bottom, top = kwargs["extent"]
            kwargs["extent"] = (
                *map(self.x.place, (left, right)),
                *map(self.y.place, (bottom, top)),
            )

    def _imshow(self, line, kwargs):
        kwargs["extent"] = image_extent(kwargs, np.shape(line["data"]))
        self._move_extent(kwargs)

    _matshow = _imshow

    def _triplot(self, line, kwargs):
        if line["triangles"] is None:
            from matplotlib.tri import Triangulation

            # of the data as given: other scales could give other triangles
            line["triangles"] = Triangulation(line["x"], line["y"]).triangles
        self._plot(line, kwargs)

    _tripcolor = _tricontour = _tricontourf = _triplot

    def __init__(self, xshift=0.0, yshift=0.0, xscale=1.0, yscale=1.0):
        self.x = _Axis(xshift, xscale)
        self.y = _Axis(yshift, yscale)

    @property
    def is_identity(self):
        return not (self.x.is_moved or self.y.is_moved)

    def transform(self):
        """The Matplotlib transform from the data as given to the data as drawn."""
        from matplotlib.transforms import Affine2D

        return (
            Affine2D()
            .translate(self.x.shift, self.y.shift)
            .scale(self.x.scale, self.y.scale)
        )

    def line(self, line):
        """An entry of a subplot with its data as drawn; ``line`` itself is not changed.

        The entry of a patch stays as it is, as a patch can have any shape: the backends
        move its outline.
        """
        mover = getattr(self, f"_{line['plot_type']}", None)
        if self.is_identity or mover is None:
            return line
        line = {**line, "kwargs": dict(line.get("kwargs") or {})}
        mover(line, line["kwargs"])
        return line

    def _along(self, is_horizontal):
        """The axis along the values of boxes or events, and the one across."""
        return (self.x, self.y) if is_horizontal else (self.y, self.x)

    def _errorbar(self, line, kwargs):
        self._plot(line, kwargs)
        self._update(line, self.x.errors, "xerr")
        self._update(line, self.y.errors, "yerr")
        for axis, scale in (("x", self.x.scale), ("y", self.y.scale)):
            if scale < 0:  # a lower limit becomes an upper one
                names = LIMITS[axis]
                flags = [kwargs.get(name, False) for name in names]
                kwargs.update(zip(names, reversed(flags), strict=True))

    def _stem(self, line, kwargs):
        if kwargs.get("orientation", "vertical") == "horizontal":
            # the places of the stems, x, lie on the y axis
            line["x"], line["y"] = self.y.place(line["x"]), self.x.place(line["y"])
            kwargs["bottom"] = self.x.place(kwargs.get("bottom", 0))
        else:
            self._plot(line, kwargs)
            kwargs["bottom"] = self.y.place(kwargs.get("bottom", 0))

    def _stairs(self, line, kwargs):
        edges = line["edges"]
        if edges is None:
            edges = np.arange(np.size(line["values"]) + 1)
        horizontal = kwargs.get("orientation", "vertical") == "horizontal"
        values, places = self._along(horizontal)
        line["edges"] = places.place(edges)
        self._update(line, values.place, "values", "baseline")

    def _axhline(self, line, kwargs):
        line["y"] = self.y.place(line["y"])

    def _axvline(self, line, kwargs):
        line["x"] = self.x.place(line["x"])

    def _hlines(self, line, kwargs):
        self._update(line, self.x.place, "xmin", "xmax")
        self._update(line, self.y.place, "y")

    def _vlines(self, line, kwargs):
        self._update(line, self.x.place, "x")
        self._update(line, self.y.place, "ymin", "ymax")

    def _point(self, point, coords="data"):
        """A point as drawn, in the axes whose coordinates are data."""
        xcoords, ycoords = coords if isinstance(coords, tuple) else (coords, coords)
        x, y = point
        return (
            self.x.place(x) if xcoords == "data" else x,
            self.y.place(y) if ycoords == "data" else y,
        )

    def _axline(self, line, kwargs):
        for name in ("xy1", "xy2"):
            self._update(line, self._point, name)
        if line["slope"] is not None:
            line["slope"] = line["slope"] * self.y.scale / self.x.scale

    def _bar_sizes(self, kwargs, across, thickness):
        if across.scale != 1:
            # A bar beside its place has the sign of its width as a direction
            is_beside = kwargs.get("align") == "edge"
            change = across.length if is_beside else across.size
            kwargs[thickness] = change(kwargs.get(thickness, 0.8))
        self._update(kwargs, self.x.errors, "xerr")
        self._update(kwargs, self.y.errors, "yerr")

    # --- bars -----------------------------------------------------------------------

    def _bar(self, line, kwargs):
        """Bars stand at 0, so their ends are scaled but not shifted."""
        line["x"] = self.x.place(line["x"])
        line["height"] = self.y.length(line["height"])
        self._update(kwargs, self.y.length, "bottom")
        self._bar_sizes(kwargs, self.x, "width")

    def _barh(self, line, kwargs):
        line["y"] = self.y.place(line["y"])
        line["width"] = self.x.length(line["width"])
        self._update(kwargs, self.x.length, "left")
        self._bar_sizes(kwargs, self.y, "height")

    def _broken_barh(self, line, kwargs):
        line["xranges"] = [
            (self.x.place(start), self.x.length(width))
            for start, width in line["xranges"]
        ]
        start, height = line["yrange"]
        line["yrange"] = self.y.place(start), self.y.length(height)

    def _hist(self, line, kwargs):
        """The bins move with the values, the counts stay."""
        horizontal = kwargs.get("orientation", "vertical") == "horizontal"
        axis = self.y if horizontal else self.x
        line["x"] = axis.datasets(line["x"])
        if np.ndim(line["bins"]) == 1:
            line["bins"] = np.sort(axis.place(line["bins"]))
        if kwargs.get("range") is not None:
            kwargs["range"] = tuple(np.sort(axis.place(kwargs["range"])))

    def _gantt(self, line, kwargs):
        line["start_times"] = self.x.place(line["start_times"])
        line["durations"] = self.x.length(line["durations"])

    def _flame_chart(self, line, kwargs):
        starts = line["start_times"]
        if starts is None:
            starts = np.zeros(len(line["labels"]))
        line["start_times"] = self.x.place(starts)
        line["values"] = self.x.length(line["values"])

    # --- areas ----------------------------------------------------------------------

    def _fill_between(self, line, kwargs):
        self._update(line, self.x.place, "x")
        self._update(line, self.y.place, "y1", "y2")

    def _fill_betweenx(self, line, kwargs):
        self._update(line, self.y.place, "y")
        self._update(line, self.x.place, "x1", "x2")

    def _fill(self, line, kwargs):
        args, axes = [], (self.x, self.y)
        count = 0  # of the arrays: a format string can follow the two of a polygon
        for arg in line["args"]:
            if not isinstance(arg, str):
                arg = axes[count % 2].place(arg)
                count += 1
            args.append(arg)
        line["args"] = args

    def _axhspan(self, line, kwargs):
        self._update(line, self.y.place, "ymin", "ymax")

    def _axvspan(self, line, kwargs):
        self._update(line, self.x.place, "xmin", "xmax")

    def _stackplot(self, line, kwargs):
        """The layers are heights on a ``base``, where the zero of the data is drawn."""
        line["x"] = self.x.place(line["x"])
        line["ys"] = [self.y.length(y) for y in line["ys"]]
        line["base"] = self.y.place(0.0)

    # --- statistics -------------------------------------------------------------------

    def _boxplot(self, line, kwargs):
        along, across = self._along(is_horizontal(kwargs))
        positions = box_positions(kwargs, len(split_datasets(line["x"])))
        widths = kwargs.get("widths")
        kwargs["widths"] = across.size(
            box_widths(positions) if widths is None else widths
        )
        kwargs["positions"] = across.place(positions)
        line["x"] = along.datasets(line["x"])
        if kwargs.get("usermedians") is not None:
            kwargs["usermedians"] = [
                None if median is None else along.place(median)
                for median in kwargs["usermedians"]
            ]
        if kwargs.get("conf_intervals") is not None:
            kwargs["conf_intervals"] = [
                None if interval is None else np.sort(along.place(interval))
                for interval in kwargs["conf_intervals"]
            ]

    def _violinplot(self, line, kwargs):
        along, across = self._along(is_horizontal(kwargs))
        positions = box_positions(kwargs, len(split_datasets(line["dataset"])))
        kwargs["positions"] = across.place(positions)
        kwargs["widths"] = across.size(kwargs.get("widths", 0.5))
        line["dataset"] = along.datasets(line["dataset"])

    def _eventplot(self, line, kwargs):
        from matplotlib.figure import Figure

        horizontal = kwargs.get("orientation", "horizontal") == "horizontal"
        along, across = self._along(horizontal)
        # Matplotlib resolves the offset and length of each row
        rows = Figure().subplots().eventplot(line["positions"], **kwargs)
        if rows:
            kwargs["lineoffsets"] = [across.place(row.get_lineoffset()) for row in rows]
            kwargs["linelengths"] = [across.size(row.get_linelength()) for row in rows]
        line["positions"] = along.datasets(line["positions"])

    def _hexbin(self, line, kwargs):
        self._plot(line, kwargs)
        if kwargs.get("extent") is not None:
            self._move_extent(kwargs)
            left, right, bottom, top = kwargs["extent"]
            # Matplotlib takes ends that grow only
            kwargs["extent"] = (*sorted((left, right)), *sorted((bottom, top)))

    def _spy(self, line, kwargs):
        kwargs["extent"] = image_extent(kwargs, np.shape(line["matrix"]))
        self._move_extent(kwargs)

    def _quiver(self, line, kwargs):
        self._plot(line, kwargs)
        line["u"] = self.x.length(line["u"])
        line["v"] = self.y.length(line["v"])

    def _streamplot(self, line, kwargs):
        self._quiver(line, kwargs)
        if kwargs.get("start_points") is not None:
            points = np.asarray(kwargs["start_points"], dtype=float)
            kwargs["start_points"] = np.column_stack(
                [self.x.place(points[:, 0]), self.y.place(points[:, 1])]
            )
        # Matplotlib takes grids that grow only
        for axis, grid, direction in ((self.x, "x", -1), (self.y, "y", 0)):
            if axis.scale < 0:
                values = np.asarray(line[grid])
                line[grid] = np.flip(values, direction if values.ndim == 2 else 0)
                for entry, names in (
                    (line, ("u", "v")),
                    (kwargs, ("color", "linewidth")),
                ):
                    for name in names:
                        if np.ndim(entry.get(name)) == 2:
                            entry[name] = np.flip(entry[name], direction)

    def _arrow(self, line, kwargs):
        self._plot(line, kwargs)
        line["dx"] = self.x.length(line["dx"])
        line["dy"] = self.y.length(line["dy"])

    # --- texts --------------------------------------------------------------------------

    def _text(self, line, kwargs):
        if kwargs.get("transform", "data") in (None, "data"):
            self._plot(line, kwargs)

    def _annotate(self, line, kwargs):
        coords = kwargs.get("xycoords", "data")
        line["xy"] = self._point(line["xy"], coords)
        if line["xytext"] is not None:
            textcoords = kwargs.get("textcoords") or coords
            line["xytext"] = self._point(line["xytext"], textcoords)
