#!/usr/bin/env python3
"""
gui_ctk.py - CustomTkinter front end (dark mode): type a DNA sequence, choose whether
it is written 5'-3' or 3'-5', see its expected nanopore current trace, slide the
sampling positions along the underlying spline, and export the plot as PNG/JPG.

Run:  python gui_ctk.py
Needs: customtkinter, matplotlib, numpy, scipy, and nanodesign.py / plotting.py /
spline.py in the same folder. Put the k-mer table (e.g. 9mer_levels_v1.txt) next to
this file to have it load automatically, or use the "Load kmer model" button.
"""
import os
from tkinter import filedialog

import customtkinter as ctk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

import nanodesign as nd
import spline
from plotting import DEFAULT_YLABEL, THEMES, draw_placeholder, plot_trace, save_figure

DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "9mer_levels_v1.txt")
ENTRY_PROMPT = "DNA Sequence"  # faint text shown in the empty entry; it is not part of the input
WINDOW_SIZE = "1000x700"       # logical pixels; CustomTkinter scales this for HiDPI screens
MIN_SIZE = (860, 560)
SEQ_FONT_MAX, SEQ_FONT_MIN = 28, 16   # entry text shrinks from MAX to MIN as it fills the box
ENTRY_MARGIN = 44              # logical pixels of the entry not usable for text
TASKBAR_ALLOWANCE = 140        # screen pixels kept free for the taskbar and title bar
MAX_NAME_LENGTH = 22           # longer model file names are shortened under the Load button

LEMON = "#FFFACD"              # lemon chiffon: button fill and accents
LEMON_HOVER = "#F0E68C"
DARK_TEXT = "#1f1f1f"          # text on lemon buttons
GHOST_HOVER = "#3a3a3a"        # hover color for the unselected direction button
TRACK_COLOR = "#3a3a3a"        # slider track
PROMPT_COLOR = "#7d7d7d"       # faint color of the entry prompt
PANEL = THEMES["dark"]["bg"]   # plot panel matches the dark plot theme
ERROR_COLOR = "#ff6b6b"
INFO_COLOR = "#b8b8b8"

# Plot text is drawn at its base size when the plot area is this many pixels tall, and
# grows or shrinks in proportion, so it stays in step with the rest of the window.
REFERENCE_PLOT_HEIGHT = 520
MIN_SCALE, MAX_SCALE = 0.85, 2.5
RESIZE_DELAY_MS = 120          # wait for resizing to settle before redrawing


def short_name(filename, limit=MAX_NAME_LENGTH):
    """Shorten a long file name with '...' so it fits under the Load button."""
    return filename if len(filename) <= limit else filename[:limit - 3] + "..."


class SequenceDesignerApp(ctk.CTk):
    """Main window: sequence entry on top, plot in the middle, then the sampling-shift
    slider and a bottom row with the model loader, strand direction, rescale and export."""

    def __init__(self):
        super().__init__()
        self.title("Nanopore Sequence Designer")
        self.place_window()                # explicit size and position, kept on screen
        self.minsize(*MIN_SIZE)

        self.model = None
        self.k = None
        self.scaled = None                 # cache of (rescaled model, lo, span)
        self.plot_state = None             # what to draw: seq, model, ylabel, note
        self.shift = 0.0                   # sampling shift in nucleotides (tenths)
        self.has_plot = False
        self.direction = nd.DIRECTIONS[0]  # how the typed sequence is written
        self.direction_buttons = {}
        self._resize_job = None

        self.font_label = ctk.CTkFont(size=22, weight="bold")
        self.font_sequence = ctk.CTkFont(size=SEQ_FONT_MAX, weight="bold")
        self.seq_size = SEQ_FONT_MAX
        self.font_ui = ctk.CTkFont(size=18)
        self.font_status = ctk.CTkFont(size=15)

        self.build_sequence_row()
        self.status = ctk.CTkLabel(self, text="", font=self.font_status)
        self.status.pack(fill="x", padx=20)
        self.build_bottom_bar()            # bottom widgets are packed before the plot,
        self.build_shift_row()             # so the plot gets whatever space is left
        self.build_plot_area()

        if os.path.exists(DEFAULT_MODEL):
            self.load_model(DEFAULT_MODEL)
        else:
            self.set_status("Load a kmer model file to begin.", error=True)
            self.render()

    def place_window(self):
        """Open centered, with a size that fits the screen. Without this the window can
        start low on the screen with its bottom row hidden behind the taskbar."""
        width, height = (int(n) for n in WINDOW_SIZE.split("x"))
        try:
            scale = ctk.ScalingTracker.get_window_scaling(self)   # HiDPI factor
            screen_w, screen_h = self.winfo_screenwidth(), self.winfo_screenheight()
            width = min(width, int((screen_w - 500) / scale))
            height = min(height, int((screen_h - 4*TASKBAR_ALLOWANCE) / scale))
            x = max(0, int((screen_w - width * scale) / 2))
            y = max(0, int((screen_h - TASKBAR_ALLOWANCE - height * scale) / 2))
            self.geometry(f"{width}x{height}+{x}+{y}")   # x, y are in screen pixels
        except Exception:                                 # fall back to size only
            self.geometry(WINDOW_SIZE)

    # ----- widget helpers -----
    def make_button(self, master, text, command, **options):
        """A rounded lemon chiffon button with dark text."""
        style = dict(font=self.font_ui, corner_radius=16, fg_color=LEMON,
                     hover_color=LEMON_HOVER, text_color=DARK_TEXT)
        style.update(options)
        return ctk.CTkButton(master, text=text, command=command, **style)

    # ----- layout -----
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
        self.make_button(row, "Plot", self.on_plot, width=120, height=60).grid(
            row=0, column=1, padx=(12, 0))

        self.gc_label = ctk.CTkLabel(row, text="", font=self.font_status, anchor="w")  # right under the box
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
        self.make_button(bar, "Export", self.on_export, width=110, height=44).grid(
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
        ctk.CTkLabel(row, text="Sampling shift (nt)", font=self.font_ui).grid(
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
        self.make_button(row, "Reset", self.on_shift_reset, width=84, height=36).grid(
            row=0, column=3)

    def build_plot_area(self):
        """Dark rounded panel holding the matplotlib canvas."""
        panel = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=16)
        panel.pack(fill="both", expand=True, padx=20, pady=(8, 12))
        self.figure = Figure(figsize=(9, 4.5), tight_layout=True, facecolor=PANEL)
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=panel)
        widget = self.canvas.get_tk_widget()
        widget.configure(background=PANEL, highlightthickness=0)
        widget.pack(fill="both", expand=True, padx=8, pady=8)
        widget.bind("<Configure>", self.on_plot_resize, add="+")

    # ----- drawing -----
    def plot_scale(self):
        """How much to enlarge the plot's text and lines: proportional to the plot's height."""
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
                       theme="dark", title_note=state["note"], shift=self.shift, scale=scale)
        self.canvas.draw()

    def on_plot_resize(self, _event=None):
        """Redraw once resizing settles, so text keeps its proportion to the window."""
        if self._resize_job is not None:
            self.after_cancel(self._resize_job)
        self._resize_job = self.after(RESIZE_DELAY_MS, self.render)

    # ----- helpers -----
    def set_status(self, message, error=False):
        """Show a message under the sequence row (red for errors)."""
        self.status.configure(text=message, text_color=ERROR_COLOR if error else INFO_COLOR)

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
        """Typing or pasting: refit the entry font and refresh the GC content."""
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
        """True once something has been typed (the faint prompt does not count)."""
        return bool(self.seq_entry.get().strip())

    def replot_if_ready(self):
        """Replot after an option changed, but only if there is a sequence to plot, so
        toggling an option before typing is not reported as an error."""
        if self.has_sequence():
            self.on_plot()

    def set_direction(self, direction):
        """Choose how the typed sequence is written (5'-3' or 3'-5') and replot."""
        self.direction = direction
        self.refresh_direction_buttons()
        self.replot_if_ready()

    def choose_model(self):
        """Ask for a model file and load it."""
        path = filedialog.askopenfilename(
            title="Choose k-mer level table",
            filetypes=[("Model tables", "*.txt *.tsv *.csv *.npz"), ("All files", "*.*")])
        if path:
            self.load_model(path)

    def load_model(self, path):
        """Load a model file, then replot if a sequence is already typed. Problems appear
        in the status line, not as crashes."""
        self.set_status("Loading model...")
        self.update_idletasks()
        self.scaled = None
        self.plot_state = None             # any earlier plot belonged to the old model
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

    # ----- actions -----
    def on_plot(self, _event=None):
        """Validate the sequence, put it in 5'-3' order, and draw its expected trace."""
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
        note = "" if self.direction == nd.DIRECTIONS[0] else \
            f"entered {self.direction}, reversed to {nd.DIRECTIONS[0]}"
        model, ylabel = self.model, DEFAULT_YLABEL
        if self.rescale_box.get() == 1:
            if self.scaled is None:
                self.scaled = nd.rescale_model(self.model)
            model, _lo, _span = self.scaled
            ylabel = "expected level (rescaled to 0-1)"
        self.plot_state = {"seq": seq, "model": model, "ylabel": ylabel, "note": note}
        self.has_plot = True
        self.set_status("")
        self.render()

    def on_shift(self, value):
        """Slider moved: round to a tenth, update the readout, and redraw if it changed."""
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
