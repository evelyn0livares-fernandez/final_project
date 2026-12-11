#!/usr/bin/env python3
"""
gui_ctk.py - CustomTkinter front end (dark mode): type a DNA sequence, choose whether
it is written 5'-3' or 3'-5', see its expected nanopore current trace, slide the
sampling positions along the underlying spline, and export the plot as PNG/JPG.

Run:  python gui_ctk.py
Needs: customtkinter, matplotlib, numpy, scipy, and sequence_to_current.py / plotting.py /
spline.py in the same folder. Put the k-mer table (e.g. 9mer_levels_v1.txt) next to
this file to have it load automatically, or use the "Load kmer model" button.
"""
import os
from tkinter import filedialog

import customtkinter as ctk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

import sequence_to_current as nd
import spline
from plotting import BASE_COLORS, DEFAULT_YLABEL, THEMES, draw_placeholder, plot_trace, save_figure

DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "9mer_levels_v1.txt")
ENTRY_PROMPT = "DNA Sequence"  # faint text shown in the empty entry
WINDOW_SIZE = "1300x850"       # fallback size if the window cannot be maximized
START_MAXIMIZED = True         # open filling the screen (below the taskbar) so the sequence is large
MIN_SIZE = (860, 560)
SEQ_FONT_MAX, SEQ_FONT_MIN = 28, 16   # entry text shrinks from MAX to MIN as it fills the box
ENTRY_MARGIN = 44              # logical pixels of the entry not usable for text
TASKBAR_ALLOWANCE = 140        # screen pixels kept free for the taskbar and title bar
PLOT_BUTTON_WIDTH = 120        # the Plot button; the options column below it is the same width
OPTION_BORDER = 3              # constant, so a button never changes size when chosen
OPTION_WIDTH = 84              # the A / C / G / Close buttons: narrower, centered in that column
SIDE_GAP = 12                  # gap between the Plot button column and the entry box / plot
MAX_NAME_LENGTH = 22           # longer model file names are shortened under the Load button

LEMON = "#FFFACD"
LEMON_HOVER = "#F0E68C"
DARK_TEXT = "#1f1f1f"
GHOST_HOVER = "#3a3a3a"        # hover color for the unselected direction button
TRACK_COLOR = "#3a3a3a"
PROMPT_COLOR = "#7d7d7d"       # faint color of the entry prompt
PANEL = THEMES["dark"]["bg"]   # plot panel matches the dark plot theme
ERROR_COLOR = "#ff6b6b"
INFO_COLOR = "#b8b8b8"

# Plot text is drawn at its base size when the plot area is this many pixels tall, and
# grows or shrinks in proportion, so it stays in step with the rest of the window.
REFERENCE_PLOT_HEIGHT = 520
MIN_SCALE, MAX_SCALE = 0.85, 2.5
RESIZE_DELAY_MS = 120


def short_name(filename, limit=MAX_NAME_LENGTH):
    """Shorten a long file name with '...' so it fits under the Load button.

    Args:
        filename: File name to show.
        limit: Maximum characters.

    Returns:
        The name, shortened with '...' if longer than limit.
    """
    return filename if len(filename) <= limit else filename[:limit - 3] + "..."


class SequenceDesignerApp(ctk.CTk):
    """Main window: sequence entry on top, plot in the middle, then the sampling-shift
    slider and a bottom row with the model loader, strand direction, rescale and export."""

    def __init__(self):
        super().__init__()
        self.title("Nanopore Sequence Designer")
        self.place_window()                # explicit size and position, kept on screen
        self.minsize(*MIN_SIZE)
        if START_MAXIMIZED:
            self.after(250, self.maximize)

        self.model = None
        self.k = None
        self.scaled = None                 # cache of (rescaled model, lo, span)
        self.plot_state = None             # what to draw: seq, model, ylabel, note
        self.shift = 0.0                   # sampling shift in nucleotides (tenths)
        self.has_plot = False
        self.selected = None               # k-mer index of the clicked level, or None
        self.choice = None                 # base picked for comparison at the clicked level
        self.option_buttons = {}
        self.direction = nd.DIRECTIONS[0]  # how the typed sequence is written
        self.direction_buttons = {}
        self._resize_job = None

        self.font_label = ctk.CTkFont(size=22, weight="bold")
        self.font_sequence = ctk.CTkFont(size=SEQ_FONT_MAX, weight="bold")
        self.seq_size = SEQ_FONT_MAX
        self.font_ui = ctk.CTkFont(size=18)
        self.font_status = ctk.CTkFont(size=15)

        self.build_sequence_row()
        self.status = ctk.CTkLabel(self, text="", font=self.font_status)   # packed only when it has text
        self.build_bottom_bar()            # bottom widgets are packed before the plot,
        self.build_shift_row()             # so the plot gets whatever space is left
        self.build_plot_area()

        if os.path.exists(DEFAULT_MODEL):
            self.load_model(DEFAULT_MODEL)
        else:
            self.set_status("Load a kmer model file to begin.", error=True)
            self.render()

    def place_window(self):
        """Window opens and fits the screen."""
        width, height = (int(n) for n in WINDOW_SIZE.split("x"))
        try:
            scale = ctk.ScalingTracker.get_window_scaling(self)
            screen_w, screen_h = self.winfo_screenwidth(), self.winfo_screenheight()
            width = min(width, int((screen_w - 40) / scale))
            height = min(height, int((screen_h - TASKBAR_ALLOWANCE) / scale))
            x = max(0, int((screen_w - width * scale) / 2))
            y = max(0, int((screen_h - TASKBAR_ALLOWANCE - height * scale) / 2))
            self.geometry(f"{width}x{height}+{x}+{y}")   # x, y are in screen pixels
        except Exception:
            self.geometry(WINDOW_SIZE)

    def maximize(self):
        """Maximize window. Falls back to the set size
        where the window manager does not support it."""
        try:
            self.state("zoomed")
        except Exception:
            pass

    # ----- widget helpers -----
    def make_button(self, master, text, command, **options):
        """A rounded lemon chiffon button with dark text.

        Args:
            master: Parent widget.
            text: Button label.
            command: Function called on click.
            **options: Extra CustomTkinter button settings.

        Returns:
            The new button widget.
        """
        style = dict(font=self.font_ui, corner_radius=16, fg_color=LEMON,
                     hover_color=LEMON_HOVER, text_color=DARK_TEXT)
        style.update(options)
        return ctk.CTkButton(master, text=text, command=command, **style)

    def build_sequence_row(self):
        """Large centered entry (faint prompt until clicked) with the Plot button beside it."""
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(fill="x", padx=20, pady=(20, 0))
        row.columnconfigure(0, weight=1)
        self.seq_entry = ctk.CTkEntry(row, height=60, font=self.font_sequence,
                                      justify="center", corner_radius=12,
                                      border_width=2, border_color=LEMON,
                                      placeholder_text=ENTRY_PROMPT,
                                      placeholder_text_color=PROMPT_COLOR)
        self.seq_entry.grid(row=0, column=0, sticky="ew")
        self.seq_entry.bind("<Return>", self.on_plot)
        self.seq_entry.bind("<KeyRelease>", self.on_sequence_edited, add="+")
        self.seq_entry.bind("<<Paste>>", lambda _e: self.after(50, self.on_sequence_edited),
                            add="+")
        self.seq_entry.bind("<Configure>", lambda _e: self.fit_sequence_font(), add="+")
        self.make_button(row, "Plot", self.on_plot, width=PLOT_BUTTON_WIDTH, height=60).grid(
            row=0, column=1, padx=(SIDE_GAP, 0))
        self.gc_label = ctk.CTkLabel(row, text="", font=self.font_status,
                                  anchor="w")                        # right under the box
        self.gc_label.grid(row=1, column=0, sticky="w", padx=6, pady=(4, 0))

    def build_bottom_bar(self):
        """Row 0: Load kmer model, the 5'-3' / 3'-5' toggle, Rescale and Export, spread out
        with equal gaps between them. Row 1: loaded model name under Load."""
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.pack(side="bottom", fill="x", padx=20, pady=(0, 16))
        for gap in (1, 3, 5):                     # equal-weight spacer columns between items
            bar.columnconfigure(gap, weight=1)

        self.make_button(bar, "Load kmer model", self.choose_model, height=44).grid(
            row=0, column=0, sticky="w")

        toggle = ctk.CTkFrame(bar, fg_color="transparent")
        toggle.grid(row=0, column=2)
        for direction in nd.DIRECTIONS:
            button = self.make_button(
                toggle, direction, lambda d=direction: self.set_direction(d),
                width=90, height=44, border_width=2)
            button.pack(side="left", padx=6)
            self.direction_buttons[direction] = button
        self.refresh_direction_buttons()

        self.rescale_box = ctk.CTkCheckBox(
            bar, text="Rescale to 0-1", font=self.font_ui, command=self.replot_if_ready,
            fg_color=LEMON, hover_color=LEMON_HOVER, checkmark_color=DARK_TEXT,
            border_color=LEMON)
        self.rescale_box.grid(row=0, column=4)
        self.make_button(bar, "Export", self.on_export, width=PLOT_BUTTON_WIDTH, height=44).grid(
            row=0, column=6, sticky="e")

        self.model_label = ctk.CTkLabel(bar, text="no model loaded", font=self.font_status,
                                        anchor="w")
        self.model_label.grid(row=1, column=0, sticky="w", padx=6, pady=(4, 0))

    def build_shift_row(self):
        """Slider that slides the sample points along the spline, in tenths of a nucleotide:
        -1.0 is one nucleotide to the left, 0.0 the baseline voltage, +1.0 one to the right."""
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(side="bottom", fill="x", padx=20, pady=(8, 28))   # clear gap above the buttons
        row.columnconfigure(1, weight=1)
        ctk.CTkLabel(row, text="Phase shift", font=self.font_ui).grid(
            row=0, column=0, padx=(0, 16))
        steps = int(round(2 * spline.MAX_SHIFT / spline.SHIFT_STEP))
        self.shift_slider = ctk.CTkSlider(
            row, from_=-spline.MAX_SHIFT, to=spline.MAX_SHIFT, number_of_steps=steps,
            command=self.on_shift, height=22, fg_color=TRACK_COLOR, progress_color=TRACK_COLOR,
            button_color=LEMON, button_hover_color=LEMON_HOVER)
        self.shift_slider.set(0.0)
        self.shift_slider.grid(row=0, column=1, sticky="ew")
        self.shift_label = ctk.CTkLabel(row, text=spline.format_shift(0.0),
                                        font=self.font_ui, width=64)
        self.shift_label.grid(row=0, column=2, padx=12)
        self.make_button(row, "Reset", self.on_shift_reset, width=PLOT_BUTTON_WIDTH, height=36).grid(
            row=0, column=3)

    def build_plot_area(self):
        """The plot panel, as wide as the sequence entry above it. A fixed column to its
        right (as wide as the Plot button above it) stays blank until a level is clicked,
        then holds the base options, so the plot never changes size."""
        area = self.plot_area = ctk.CTkFrame(self, fg_color="transparent")
        area.pack(fill="both", expand=True, padx=20, pady=(2, 12))
        area.columnconfigure(0, weight=1)
        area.columnconfigure(1, minsize=PLOT_BUTTON_WIDTH + SIDE_GAP)
        area.rowconfigure(0, weight=1)
        panel = ctk.CTkFrame(area, fg_color=PANEL, corner_radius=16)
        panel.grid(row=0, column=0, sticky="nsew")
        self.side = ctk.CTkFrame(area, fg_color="transparent", width=PLOT_BUTTON_WIDTH + SIDE_GAP,
                                 height=10)
        self.side.pack_propagate(False)    # keep the column's width even when it is empty
        self.side.grid(row=0, column=1, sticky="nsew")
        self.figure = Figure(figsize=(9, 4.5), tight_layout=True, facecolor=PANEL)
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=panel)
        widget = self.canvas.get_tk_widget()
        widget.configure(background=PANEL, highlightthickness=0)
        widget.pack(fill="both", expand=True, padx=8, pady=8)
        widget.bind("<Configure>", self.on_plot_resize, add="+")
        self.canvas.mpl_connect("button_press_event", self.on_plot_click)

    def on_plot_click(self, event):
        """Click on a plateau: select that level and offer the other three bases for its
        first base. Nothing about the typed sequence changes.

        Args:
            event: matplotlib mouse event (position of the click).

        Returns:
            None.
        """
        if self.plot_state is None or event.inaxes is not self.ax or event.xdata is None:
            return
        if event.button != 1:
            return
        seq = self.plot_state["seq"]
        means = [m for m, _ in nd.seq_to_levels(seq, self.model, self.k)]
        slots, _values = spline.sample_shifted(means, self.shift)
        level = spline.level_at(event.xdata, self.shift, slots)
        if level is None:
            return
        self.selected, self.choice = level, None
        self.show_options(seq[level])
        self.render()

    def show_options(self, base):
        """Fill the blank column right of the plot with a button for each other base, centered
        under the Plot button. Their colors match the faded traces in the plot.

        Args:
            base: The base currently at the selected level.

        Returns:
            None.
        """
        self.hide_options()
        box = ctk.CTkFrame(self.side, fg_color="transparent")
        box.pack(fill="x", padx=(SIDE_GAP, 0), pady=(10, 0))
        ctk.CTkLabel(box, text=f"Level {self.selected + 1}\nSelected:\nChange Base to",
                     font=self.font_status, justify="center", wraplength=PLOT_BUTTON_WIDTH
                     ).pack(fill="x", pady=(0, 8))
        for other in nd.BASES:
            if other != base:
                color = BASE_COLORS[other]
                button = self.make_button(
                    box, other, lambda b=other: self.on_choice(b), width=OPTION_WIDTH,
                    height=44, fg_color="transparent", hover_color=GHOST_HOVER,
                    text_color=color, border_width=OPTION_BORDER, border_color=color)
                button.pack(pady=4)
                self.option_buttons[other] = button
        self.make_button(box, "Close", self.clear_selection, width=OPTION_WIDTH, height=36,
                         fg_color="transparent", hover_color=GHOST_HOVER, text_color=LEMON,
                         border_width=2, border_color=LEMON).pack(pady=(10, 0))

    def hide_options(self):
        """Empty the options column (it keeps its width, so the plot does not move)."""
        for child in self.side.winfo_children():
            child.destroy()
        self.option_buttons = {}

    def on_choice(self, base):
        """Show only the chosen base's trace, at full strength, next to the original.
        Choosing the same base again goes back to showing all three, faded.

        Args:
            base: The replacement base the user chose (A, C, G or T).

        Returns:
            None.
        """
        if self.selected is None:
            return
        self.choice = None if self.choice == base else base
        for other, button in self.option_buttons.items():
            color = BASE_COLORS[other]
            if other == self.choice:           # chosen: filled in; the rest stay outlined
                button.configure(fg_color=color, hover_color=color, text_color=DARK_TEXT)
            else:
                button.configure(fg_color="transparent", hover_color=GHOST_HOVER, text_color=color)
        self.render()

    def clear_selection(self, redraw=True):
        """Forget the clicked level and empty the options column.

        Args:
            redraw: Redraw the plot afterwards.

        Returns:
            None.
        """
        had_selection = self.selected is not None
        self.selected, self.choice = None, None
        self.hide_options()
        if redraw and had_selection and self.plot_state is not None:
            self.render()

    # ----- drawing -----
    def plot_scale(self):
        """How much to enlarge the plot's text and lines: proportional to the plot's height.

        Returns:
            Float multiplier for text and line sizes, based on the plot's current width.
        """
        height = self.canvas.get_tk_widget().winfo_height()
        return max(MIN_SCALE, min(MAX_SCALE, height / REFERENCE_PLOT_HEIGHT))

    def render(self):
        """Redraw the plot area from the stored state, without touching the status line.
        Before anything has been plotted this shows a dark placeholder, never a blank
        white panel."""
        scale = self.plot_scale()
        if self.plot_state is None:
            message = ("Load a kmer model to begin" if self.model is None
                       else "Enter a DNA sequence and press Plot")
            draw_placeholder(self.ax, message, theme="dark", scale=scale)
        else:
            state = self.plot_state
            plot_trace(self.ax, state["seq"], state["model"], self.k, ylabel=state["ylabel"],
                       theme="dark", title_note=state["note"], shift=self.shift, scale=scale,
                       selected=self.selected, choice=self.choice)
        self.canvas.draw()

    def on_plot_resize(self, _event=None):
        """Redraw once resizing settles, so text keeps its proportion to the window.

        Args:
            _event: Tk resize event (unused).

        Returns:
            None.
        """
        if self._resize_job is not None:
            self.after_cancel(self._resize_job)
        self._resize_job = self.after(RESIZE_DELAY_MS, self.render)

    def set_status(self, message, error=False):
        """Show a message under the sequence row (red for errors).

        Args:
            message: Text to show under the sequence row.
            error: True to show it in red.

        Returns:
            None.
        """
        self.status.configure(text=message, text_color=ERROR_COLOR if error else INFO_COLOR)
        if not hasattr(self, "plot_area"):
            return
        if message:                        # an empty status takes no room above the plot
            self.status.pack(fill="x", padx=20, before=self.plot_area)
        else:
            self.status.pack_forget()

    def refresh_direction_buttons(self):
        """Fill the selected direction button with lemon; outline the other one."""
        for direction, button in self.direction_buttons.items():
            if direction == self.direction:
                button.configure(fg_color=LEMON, hover_color=LEMON_HOVER,
                                 text_color=DARK_TEXT, border_color=LEMON)
            else:
                button.configure(fg_color="transparent", hover_color=GHOST_HOVER,
                                 text_color=LEMON, border_color=LEMON)

    def on_sequence_edited(self, _event=None):
        """Typing or pasting: refit the entry font and refresh the GC content.

        Args:
            _event: Tk key event (unused).

        Returns:
            None.
        """
        self.fit_sequence_font()
        self.update_gc()

    def fit_sequence_font(self):
        """Shrink the entry text as the sequence outgrows the box, down to a minimum size;
        past that the entry scrolls as usual. Grows back when the text gets shorter."""
        try:
            scale = ctk.ScalingTracker.get_window_scaling(self)
            room = self.seq_entry.winfo_width() / scale - ENTRY_MARGIN
            text = self.seq_entry.get()
            if room <= 0:
                return
            width = self.font_sequence.measure(text) if text else 0
            size = SEQ_FONT_MAX if width <= 0 else self.seq_size * room / width
            size = int(max(SEQ_FONT_MIN, min(SEQ_FONT_MAX, size)))
        except Exception:                          # measuring is cosmetic; never break typing
            return
        if size != self.seq_size:
            self.seq_size = size
            self.font_sequence.configure(size=size)

    def update_gc(self):
        """Show the GC content of what is typed (blank until there is a sequence)."""
        gc = nd.gc_content(self.seq_entry.get()) if hasattr(self, "seq_entry") else None
        self.gc_label.configure(text="" if gc is None else f"GC content: {100 * gc:.1f}%")

    def has_sequence(self):
        """True once something has been typed (the faint prompt does not count).

        Returns:
            True if the user has typed something (the prompt text does not count).
        """
        return bool(self.seq_entry.get().strip())

    def replot_if_ready(self):
        """Replot after an option changed, but only if there is a sequence to plot, so
        toggling an option before typing is not reported as an error."""
        if self.has_sequence():
            self.on_plot()

    def set_direction(self, direction):
        """Choose how the typed sequence is written (5'-3' or 3'-5') and replot.

        Args:
            direction: '5'-3'' or '3'-5''.

        Returns:
            None.
        """
        self.direction = direction
        self.refresh_direction_buttons()
        self.replot_if_ready()

    def choose_model(self):
        """Ask for a model file and load it."""
        path = filedialog.askopenfilename(
            title="Choose k-mer level table",
            filetypes = [("Model tables", "*.txt *.tsv *.csv"), ("All files", "*.*")])
        if path:
            self.load_model(path)

    def load_model(self, path):
        """Load a model file, then replot if a sequence is already typed. Problems appear
        in the status line, not as crashes.

        Args:
            path: Path to a k-mer table file.

        Returns:
            None. Shows an error in the status line if the file is bad.
        """
        self.set_status("Loading model...")
        self.update_idletasks()
        self.scaled = None
        self.plot_state = None             # any earlier plot belonged to the old model
        self.clear_selection(redraw=False)
        try:
            self.model, self.k = nd.load_model(path)
        except (OSError, ValueError, KeyError) as err:
            self.model, self.k = None, None
            self.model_label.configure(text="no model loaded")
            self.set_status(f"Could not load model: {err}", error=True)
            self.render()
            return
        self.model_label.configure(
            text=f"{short_name(os.path.basename(path))}  ({self.k}-mers)")
        self.set_status("")
        if self.has_sequence():
            self.on_plot()
        else:
            self.render()

    def on_plot(self, _event=None):
        """Validate the sequence, put it in 5'-3' order, and draw its expected trace.

        Args:
            _event: Tk event (unused).

        Returns:
            None.
        """
        if self.model is None:
            self.set_status("Load a kmer model file first.", error=True)
            return
        if not self.has_sequence():
            self.set_status("Enter a DNA sequence first.", error=True)
            return
        try:
            typed = nd.clean_sequence(self.seq_entry.get(), self.k)
        except ValueError as err:
            self.set_status(str(err), error=True)
            return
        seq = nd.orient_sequence(typed, self.direction)

        note = ""
        (model, ylabel) = self.model, DEFAULT_YLABEL
        if self.rescale_box.get() == 1:
            if self.scaled is None:
                self.scaled = nd.rescale_model(self.model)
            model, _lo, _span = self.scaled
            ylabel = "expected level (rescaled to 0-1)"
        self.plot_state = {"seq": seq, "model": model, "ylabel": ylabel, "note": note,
                           "direction": self.direction}
        self.clear_selection(redraw=False)
        self.has_plot = True
        self.set_status("")
        self.render()

    def on_shift(self, value):
        """Slider moved: round to a tenth, update the readout, and redraw if it changed.

        Args:
            value: Raw slider value.

        Returns:
            None.
        """
        shift = spline.snap_shift(value)
        self.shift_label.configure(text=spline.format_shift(shift))
        if shift != self.shift:
            self.shift = shift
            self.render()

    def on_shift_reset(self):
        """Put the slider back at the baseline voltage (shift 0.0)."""
        self.shift_slider.set(0.0)
        self.on_shift(0.0)

    def on_export(self):
        """Save the current plot as a PNG or JPG chosen in a file dialog."""
        if not self.has_plot:
            self.set_status("Plot a sequence first, then export.", error=True)
            return
        path = filedialog.asksaveasfilename(
            title="Export plot", defaultextension=".png",
            filetypes=[("PNG image", "*.png"), ("JPEG image", "*.jpg *.jpeg")])
        if not path:
            return
        try:
            save_figure(self.figure, path)
        except (OSError, ValueError) as err:
            self.set_status(f"Could not export: {err}", error=True)
            return
        self.set_status(f"Saved {os.path.basename(path)}")


def main():
    """Create the window and start the event loop."""
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")
    SequenceDesignerApp().mainloop()


if __name__ == "__main__":
    main()
