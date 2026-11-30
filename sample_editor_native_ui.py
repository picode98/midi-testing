import multiprocessing
import threading
import queue
import pathlib

import numpy as np

import dataclasses
from enum import StrEnum

from sample_editor_effect import EffectSettings, LoopedRegion, SampleEditorSnapshot, Modifier

from typing import List, Tuple, Dict, Optional


class IncomingMessageType(StrEnum):
    SET_SAMPLE = 'set_sample'
    LOAD_PROJECT_DATA = 'load_project_data'
    UPDATE_RECORDING_STATE = 'update_recording_state'

class OutgoingMessageType(StrEnum):
    SET_PROJECT_FOLDER = 'set_project_folder'
    SET_EDIT_WINDOW = 'set_edit_window'
    SET_EDIT_SAMPLES = 'set_edit_samples'
    SET_LOOP_REGIONS = 'set_loop_regions'
    SET_ACTIVE_SNAPSHOT = 'set_active_snapshot'
    SET_PROJECT_SETTING_VALUE = 'set_project_setting_value'
    SET_EFFECT_SETTING_VALUE = 'set_effect_setting_value'
    SET_ACTIVE_MODIFIER = 'set_active_modifier'
    SET_SAMPLE_SIZE = 'set_sample_size'
    SET_MODIFIER_SAMPLE_SIZE = 'set_modifier_sample_size'
    REPLACE_SAMPLE_WITH_FILE = 'replace_sample_with_file'
    APPLY_EFFECT_IMMEDIATE = 'apply_effect_immediate'
    RECORD_START = 'record_start'
    RECORD_PAUSE = 'record_pause'
    RECORD_CONTINUE = 'record_continue'
    RECORD_STOP = 'record_stop'
    APPLICATION_EXIT = 'application_exit'

class SampleExtendMode(StrEnum):
    ADD_SINE_WAVE = 'add_sine_wave'
    ADD_SILENCE = 'add_silence'
    ADD_LOOP = 'add_loop'

def _visualization_worker(ui_process_send_queue: multiprocessing.Queue, ui_process_recv_queue: multiprocessing.Queue, effect_settings_info: Dict[str, Dict[str, EffectSettings]]):
    import wx
    import wx.dataview
    import wx.svg
    import wx.lib.newevent
    import wx.lib.scrolledpanel

    from matplotlib.figure import Figure
    from matplotlib.axes import Axes


    # Implement the default Matplotlib key bindings.
    from matplotlib.backend_bases import key_press_handler, _Mode, MouseButton
    from matplotlib.backends.backend_wxagg import (FigureCanvasWxAgg, NavigationToolbar2WxAgg)

    ActiveItemChangedEvent, EVT_ACTIVE_ITEM_CHANGED = wx.lib.newevent.NewEvent()
    AxesMovedEvent, EVT_AXES_MOVED = wx.lib.newevent.NewEvent()
    GraphSelectionEvent, EVT_GRAPH_SELECTED = wx.lib.newevent.NewEvent()

    class FigureCanvasWithAxesMovedHook(FigureCanvasWxAgg):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)

            self.existing_x_lim = None
            self.existing_y_lim = None

        def gui_repaint(self, drawDC=None):
            super().gui_repaint(drawDC)
            if len(self.figure.axes) > 0:
                axes = self.figure.gca()
                new_xlim, new_ylim = axes.get_xbound(), axes.get_ybound()

                if new_xlim != self.existing_x_lim or new_ylim != self.existing_y_lim:
                    self.existing_x_lim = new_xlim
                    self.existing_y_lim = new_ylim

                    wx.PostEvent(self.GetEventHandler(), AxesMovedEvent())

    @dataclasses.dataclass
    class SelectInfo:
        start_xy: Tuple[float, float]
        start_data: Tuple[float, float]
        cid: int
        axes: List[Axes]


    class SampleEditorToolbar(NavigationToolbar2WxAgg):
        SELECT = 'select'

        toolitems = (
            ('Home', 'Reset view to full sample', 'home', 'home'),
            ('Back', 'Back to previous view', 'back', 'back'),
            ('Forward', 'Forward to next view', 'forward', 'forward'),
            (None, None, None, None),
            ('Pan',
                'Left button pans, Right button zooms\n'
                'x/y fixes axis, CTRL fixes aspect',
                'move', 'pan'),
            ('Zoom', 'Zoom to rectangle\nx/y fixes axis', 'zoom_to_rect', 'zoom'),
            # ('Select', 'Select points to edit', 'zoom_to_rect', 'select'),
            # ('Subplots', 'Configure subplots', 'subplots', 'configure_subplots')
        )

        def __init__(self, canvas, coordinates=True, *, style=wx.TB_BOTTOM):
            super().__init__(canvas, coordinates, style=style)

            self._feather_size_textbox = wx.SpinCtrlDouble(self, wx.ID_ANY, min=0.0, max=100.0, inc=0.1, initial=50.0)
            self._feather_size_textbox.Show(False)

            self.wx_ids['Select'] = \
                self.InsertTool(
                    pos=len(self.toolitems),
                    toolId=-1,
                    bitmap=self._icon("zoom_to_rect.svg"),
                    bmpDisabled=wx.NullBitmap,
                    label='Select', shortHelp='Select points to edit',
                    kind=wx.ITEM_CHECK
                ).Id
            self.Bind(wx.EVT_TOOL, self.select,
                      id=self.wx_ids['Select'])

            self.InsertControl(len(self.toolitems) + 1, self._feather_size_textbox)

            self.home_xlim = None
            self.home_ylim = None

            self._select_info = None
            self._selection_masks = None

            self.Realize()

        def home(self, *args) -> None:
            if self.home_xlim is not None and self.home_ylim is not None:
                axes = self.canvas.figure.gca()

                axes.set_xlim(self.home_xlim)
                axes.set_ylim(self.home_ylim)

                self.push_current()
                self._update_view()

        def _zoom_pan_handler(self, event):
            if self.mode == _Mode.PAN:
                if event.name == "button_press_event":
                    self.press_pan(event)
                elif event.name == "button_release_event":
                    self.release_pan(event)
            if self.mode == _Mode.ZOOM:
                if event.name == "button_press_event":
                    self.press_zoom(event)
                elif event.name == "button_release_event":
                    self.release_zoom(event)
            if self.mode == SampleEditorToolbar.SELECT:
                if event.name == "button_press_event":
                    self.press_select(event)
                elif event.name == "button_release_event":
                    self.release_select(event)

        def _update_buttons_checked(self):
            if "Pan" in self.wx_ids:
                self.ToggleTool(self.wx_ids["Pan"], hasattr(self.mode, 'name') and self.mode.name == "PAN")
            if "Zoom" in self.wx_ids:
                self.ToggleTool(self.wx_ids["Zoom"], hasattr(self.mode, 'name') and self.mode.name == "ZOOM")

            self.ToggleTool(self.wx_ids["Select"], self.mode == SampleEditorToolbar.SELECT)

            self._feather_size_textbox.Show(self.mode == SampleEditorToolbar.SELECT)

        def select(self, *args):
            if not self.canvas.widgetlock.available(self):
                self.set_message("select unavailable")
                return
            """Toggle selection mode."""
            if self.mode == SampleEditorToolbar.SELECT:
                self.mode = _Mode.NONE
                self.canvas.widgetlock.release(self)
            else:
                self.mode = SampleEditorToolbar.SELECT
                self.canvas.widgetlock(self)
            for a in self.canvas.figure.get_axes():
                a.set_navigate_mode('SELECT' if self.mode == SampleEditorToolbar.SELECT else None)

            self._update_buttons_checked()

        def press_select(self, event):
            """Callback for mouse button press in zoom to rect mode."""
            print(f'press_select({event})')

            if (event.button not in [MouseButton.LEFT, MouseButton.RIGHT]
                    or event.x is None or event.y is None):
                return
    
            axes = self._start_event_axes_interaction(event, method="zoom")
            if not axes:
                return
    
            id_select = self.canvas.mpl_connect(
                "motion_notify_event", self.drag_select)

            self._select_info = SelectInfo(start_xy=(event.x, event.y), start_data=(event.xdata.item(), event.ydata.item()), axes=axes, cid=id_select)

        def drag_select(self, event):
            """Callback for dragging in select mode."""
            print(f'drag_select({event})')

            start_xy = self._select_info.start_xy
            ax = self._select_info.axes[0]
            (x1, y1), (x2, y2) = np.clip(
                [start_xy, [event.x, event.y]], ax.bbox.min, ax.bbox.max)
    
            self.draw_rubberband(event, x1, y1, x2, y2)

        def clear_selection(self, axes: Axes):
            self._selection_masks = None
            self.draw_selection(axes)

        def draw_selection(self, axes: Axes):
            selected_x_data = []
            selected_y_data = []
            selection_line = None

            mask_idx = 0
            for line in axes.get_lines():
                if line.get_gid() == '_selection_line':
                    selection_line = line
                elif self._selection_masks is not None and mask_idx < len(self._selection_masks):
                    x_data, y_data = line.get_data()
                    selection_mask = self._selection_masks[mask_idx]
                    selected_x_data.append(x_data[selection_mask])
                    selected_y_data.append(y_data[selection_mask])
                    mask_idx += 1

            
            combined_x_data = np.concatenate(selected_x_data) if len(selected_x_data) >= 1 else np.array([])
            combined_y_data = np.concatenate(selected_y_data) if len(selected_y_data) >= 1 else np.array([])

            if selection_line is None:
                selection_line = axes.plot(combined_x_data, combined_y_data)[0]
                selection_line.set_gid('_selection_line')
            else:
                selection_line.set_data(combined_x_data, combined_y_data)

            self.canvas.draw()

            return combined_x_data, combined_y_data

        def release_select(self, event):
            """Callback for mouse button release in select mode."""
            print(f'release_select({event})')

            if self._select_info is None:
                return

            # We don't check the event button here, so that zooms can be cancelled
            # by (pressing and) releasing another mouse button.
            self.canvas.mpl_disconnect(self._select_info.cid)
            self.remove_rubberband()

            axes = self._select_info.axes[0]
            start_x, start_y = self._select_info.start_data
            release_x_data, release_y_data = axes.transData.inverted().transform((event.x, event.y))
            release_x_data = np.clip(release_x_data, *axes.get_xlim()).item()
            release_y_data = np.clip(release_y_data, *axes.get_ylim()).item()
            x_bounds, y_bounds = (min(start_x, release_x_data), max(start_x, release_x_data)), (min(start_y, release_y_data), max(start_y, release_y_data))

            self._selection_masks = []
            for line in axes.get_lines():
                if line.get_gid() != '_selection_line':
                    x_data, y_data = line.get_data()
                    selection_mask = (x_data >= x_bounds[0]) & (x_data <= x_bounds[1]) & (y_data >= y_bounds[0]) & (y_data <= y_bounds[1])
                    self._selection_masks.append(selection_mask)

            combined_x_data, combined_y_data = self.draw_selection(axes)

            wx.PostEvent(self.GetEventHandler(), GraphSelectionEvent(x_bounds=x_bounds, y_bounds=y_bounds, masks=self._selection_masks, x_data=combined_x_data, y_data=combined_y_data,
                                                                     feather_size=(None if self._feather_size_textbox.GetTextValue() == '' else self._feather_size_textbox.GetValue())))

    class SVGButton(wx.Button):
        def __init__(self, parent: wx.Window, id: int, label: str, svg_filepath: pathlib.Path) -> None:
            super().__init__(parent, id, label)

            self.set_image(svg_filepath)
            # self.Bind(wx.EVT_SIZE, lambda event: self.render_image())

        def set_image(self, svg_filepath: pathlib.Path):
            # dc = wx.PaintDC(self)
            # dc.SetBackground(wx.Brush(wx.Colour('white')))
            # dc.Clear()

            self.img: wx.svg.SVGimage = wx.svg.SVGimage.CreateFromFile(str(svg_filepath))
            self.render_image()

        def render_image(self):
            img_size = self.GetSize()
            img_size.IncBy(-10, -10)
            rendered_bitmap = self.img.ConvertToScaledBitmap(img_size)
            self.SetBitmap(wx.BitmapBundle(rendered_bitmap))

            # ctx = wx.GraphicsContext.Create(dc)
            # self.img.RenderToGC(ctx, scale)

    class SnapshotHistoryWidget(wx.lib.scrolledpanel.ScrolledPanel):
        def __init__(self, parent, height: int):
            super().__init__(parent)
            self.history_widgets: List[Tuple[Figure, FigureCanvasWxAgg]] = []
            self.height = height

            self.item_sizer = wx.BoxSizer(orient=wx.HORIZONTAL)
            self.SetSizer(self.item_sizer)

            self.SetupScrolling(scroll_x=True, scroll_y=False)

            self.active_index = None

        def set_active(self, index: int):
            # if self.active_index is not None:
            #     self.history_widgets[self.active_index][1].SetWindowStyle(wx.BORDER_SIMPLE)

            # self.history_widgets[index][1].get_tk_widget().configure(highlightthickness=2, highlightcolor='blue')
            self.active_index = index

        def add_entry(self, sample: np.ndarray, sample_desc: str):
            new_figure = Figure(figsize=(1.5 * self.height / 100, self.height / 100), dpi=100)
            new_axes = new_figure.gca()
            new_axes.set_axis_off()
            new_axes.plot(np.arange(sample.shape[0]), sample)

            desc_text = wx.StaticText(self, wx.ID_ANY, label=sample_desc, style=wx.ALIGN_CENTRE_HORIZONTAL)
            desc_text.Wrap(int(1.5 * self.height))

            item_label_sizer = wx.BoxSizer(orient=wx.VERTICAL)
            item_label_sizer.Add(desc_text, wx.SizerFlags().Align(wx.CENTER))

            new_canvas = FigureCanvasWxAgg(self, wx.ID_ANY, figure=new_figure)
            new_canvas.draw()

            item_label_sizer.Add(new_canvas)
            self.item_sizer.Add(item_label_sizer)

            def _on_click(event, index=len(self.history_widgets)):
                print('Setting ' + str(index) + ' to active.')
                self.set_active(index)
                wx.PostEvent(self.GetEventHandler(), ActiveItemChangedEvent(index=index))

            new_canvas.mpl_connect('button_release_event', _on_click)

            # wx.CallLater(1000, lambda: new_canvas._on_size(None))

            self.history_widgets.append((new_figure, new_canvas))

        def clear_entries(self):
            self.item_sizer.Clear()
            self.history_widgets.clear()
            self.active_index = None

    class ModifySampleDialog(wx.Dialog):
        def __init__(self, parent, current_length: int | float, length_units: str, enable_sine_fill: bool):
            super().__init__(parent, wx.ID_ANY, title='Modify Sample')

            self.result_length: Optional[int | float] = None
            self.result_add_mode: Optional[SampleExtendMode] = None

            self.form_sizer = wx.GridSizer(cols=2, gap=wx.Size(5, 5))
            self.form_sizer.Add(wx.StaticText(self, wx.ID_ANY, f'New sample length ({length_units}):'))
            self.num_wavelengths_entry = wx.SpinCtrl(self, wx.ID_ANY, initial=current_length, min=1, max=(2 ** 31 - 1)) if isinstance(current_length, int) else \
                                         wx.SpinCtrlDouble(self, wx.ID_ANY, initial=current_length, min=0.0, max=(2 ** 31 - 1), inc=0.01)
            self.form_sizer.Add(self.num_wavelengths_entry)
            self.form_sizer.Add(wx.StaticText(self, wx.ID_ANY, 'Fill additional sample length with:'))
            self.fill_option_sine_button = wx.RadioButton(self, wx.ID_ANY, label='Sine wave', style=wx.RB_GROUP)
            self.fill_option_sine_button.Enable(enable_sine_fill)
            self.fill_option_silence_button = wx.RadioButton(self, wx.ID_ANY, label='Silence')
            self.fill_option_silence_button.SetValue(True)
            self.fill_option_loop_button = wx.RadioButton(self, wx.ID_ANY, label='Loop of the current sample')
            self.form_sizer.Add(self.fill_option_sine_button)
            self.form_sizer.Add(wx.Size(0, 0))
            self.form_sizer.Add(self.fill_option_silence_button)
            self.form_sizer.Add(wx.Size(0, 0))
            self.form_sizer.Add(self.fill_option_loop_button)

            self.main_sizer = wx.BoxSizer(orient=wx.VERTICAL)
            self.btn_sizer = wx.BoxSizer(orient=wx.HORIZONTAL)
            self.ok_btn = wx.Button(self, wx.ID_OK, label='OK')
            self.ok_btn.Bind(wx.EVT_BUTTON, self._on_OK_click)
            self.cancel_btn = wx.Button(self, wx.ID_CANCEL, label='Cancel')
            self.cancel_btn.Bind(wx.EVT_BUTTON, lambda event: self.EndModal(wx.ID_CANCEL))
            self.btn_sizer.AddStretchSpacer(prop=1)
            self.btn_sizer.Add(self.ok_btn)
            self.btn_sizer.AddSpacer(5)
            self.btn_sizer.Add(self.cancel_btn)

            self.main_sizer.Add(self.form_sizer, wx.SizerFlags().Expand().Border(wx.ALL, 5))
            self.main_sizer.Add(self.btn_sizer, wx.SizerFlags().Expand().Border(wx.ALL, 5))
            self.SetSizerAndFit(self.main_sizer)

        def _on_OK_click(self, event):
            self.result_length = self.num_wavelengths_entry.GetValue()
            self.result_add_mode = (SampleExtendMode.ADD_SINE_WAVE if self.fill_option_sine_button.GetValue() else (SampleExtendMode.ADD_SILENCE if self.fill_option_silence_button.GetValue() else SampleExtendMode.ADD_LOOP))
            self.EndModal(wx.ID_OK)

    class WindowDropTarget(wx.FileDropTarget):
        def __init__(self, app: 'SampleEditorNativeUIApplication'):
            super().__init__()
            self._app = app

        def OnDropFiles(self, x: int, y: int, filenames: List[str]) -> bool:
            if len(filenames) >= 2:
                return False
            else:
                drop_path = pathlib.Path(filenames[0])
                if drop_path.is_dir():
                    ui_process_send_queue.put_nowait((OutgoingMessageType.SET_PROJECT_FOLDER, drop_path))
                    return True
                elif drop_path.name.endswith('.wav'):
                    page_idx = self._app.sample_view_page_container.GetSelection()
                    ui_process_send_queue.put_nowait((OutgoingMessageType.REPLACE_SAMPLE_WITH_FILE, drop_path, (page_idx - 1 if page_idx >= 1 else None)))
                    return True
                else:
                    return False


    # class EditLoopRegionDialog(wx.Dialog):
    #     def __init__(self, parent, current_wavelengths: int):
    #         super().__init__(parent, wx.ID_ANY, title='Modify Wavelengths')
    #
    #         self.result_start: Optional[float] = None
    #         self.result_end: Optional[float] = None
    #         self.result_duration: Optional[float] = None
    #
    #         self.form_sizer = wx.GridSizer(cols=2, gap=wx.Size(5, 5))
    #         self.form_sizer.Add(wx.StaticText(self, wx.ID_ANY, 'Loop start (relative to containing loop):'))
    #         self.start_entry = wx.SpinCtrlDouble(self, wx.ID_ANY, initial=current_wavelengths, min=1, max=(2 ** 31 - 1))
    #         self.form_sizer.Add(self.num_wavelengths_entry)

    class SampleEditorNativeUIApplication(wx.App):
        def OnInit(self):
            self.main_window = wx.Frame(None, wx.ID_ANY, title='Sample Editor')

            self.window_menu = wx.MenuBar()

            self.window_project_menu = wx.Menu()
            self.main_window.Bind(wx.EVT_MENU, lambda _: self._set_project_folder(), self.window_project_menu.Append(-1, item='Set Project Folder...'))
            self.window_menu.Append(self.window_project_menu, 'Project')
            self.window_edit_menu = wx.Menu()
            self.auto_add_looped_region_item = self.window_edit_menu.AppendCheckItem(-1, item='Auto-Add Looped Regions\tCtrl+L')
            self.main_window.Bind(wx.EVT_MENU, lambda _: self._auto_add_looped_region_toggled(), self.auto_add_looped_region_item)
            self.window_edit_menu.AppendSeparator()
            self.main_window.Bind(wx.EVT_MENU, lambda _: self._undo_snapshot(), self.window_edit_menu.Append(-1, item='Undo (Use Previous Snapshot)\tCtrl+Z'))
            self.main_window.Bind(wx.EVT_MENU, lambda _: self._redo_snapshot(), self.window_edit_menu.Append(-1, item='Redo (Use Next Snapshot)\tCtrl+Y'))
            self.window_menu.Append(self.window_edit_menu, 'Edit')
            self.main_window.SetMenuBar(self.window_menu)

            self.main_window.SetDropTarget(WindowDropTarget(self))

            self.sample_view_page_container = wx.Notebook(self.main_window, wx.ID_ANY)
            self.sample_view_page_container.Bind(wx.EVT_NOTEBOOK_PAGE_CHANGED, self._on_sample_view_page_changed)
            self.primary_sample_page = wx.NotebookPage(self.sample_view_page_container, wx.ID_ANY)

            self.modifier_sample_pages: Dict[str, Tuple[wx.NotebookPage, int, FigureCanvasWxAgg, SampleEditorToolbar, wx.StaticText]] = dict()

            wave_graph = Figure(figsize=(5, 4), dpi=100)

            self.active_wave_graph = FigureCanvasWithAxesMovedHook(self.primary_sample_page, wx.ID_ANY, figure=wave_graph)
            self.active_wave_graph.draw()

            # pack_toolbar=False will make it easier to use a layout manager later on.
            self.active_wave_toolbar = SampleEditorToolbar(self.active_wave_graph)
            self.active_wave_toolbar.Bind(EVT_GRAPH_SELECTED, lambda event: self._on_sample_selection_changed(event, None))
            self.active_wave_toolbar.update()

            self.active_wave_last_drawn_num_wavelengths = None
            self.active_wave_last_drawn_sample_length = None

            self.bottom_toolbar_sizer = wx.BoxSizer(orient=wx.HORIZONTAL)
            self.active_wave_num_wavelengths_text = wx.StaticText(self.primary_sample_page, wx.ID_ANY,
                                                                  label='[unknown] wavelengths')
            self.active_wave_modify_wavelengths_button = wx.Button(self.primary_sample_page, wx.ID_ANY, label='Modify...')
            self.active_wave_modify_wavelengths_button.Bind(wx.EVT_BUTTON, self._on_modify_main_sample_button_click)

            self.bottom_toolbar_sizer.Add(self.active_wave_toolbar, proportion=1)
            self.bottom_toolbar_sizer.Add(self.active_wave_num_wavelengths_text, wx.SizerFlags().CenterVertical())
            self.bottom_toolbar_sizer.AddSpacer(5)
            self.bottom_toolbar_sizer.Add(self.active_wave_modify_wavelengths_button, wx.SizerFlags().CenterVertical())

            self.history_view = SnapshotHistoryWidget(self.main_window, 100)
            self.history_view.Bind(EVT_ACTIVE_ITEM_CHANGED, self._on_sample_history_selection)

            self.active_wave_graph.mpl_connect("key_press_event", key_press_handler)
            # self.active_wave_graph.Bind(EVT_AXES_MOVED, self._on_active_plot_moved)

            self.sample_view_sizer = wx.BoxSizer(orient=wx.VERTICAL)
            self.sample_view_sizer.Add(self.active_wave_graph, wx.SizerFlags(proportion=1).Expand())
            self.sample_view_sizer.Add(self.bottom_toolbar_sizer, wx.SizerFlags().Expand())

            self.primary_sample_page.SetSizerAndFit(self.sample_view_sizer)
            self.sample_view_page_container.AddPage(self.primary_sample_page, 'Primary Sample')

            self.center_column_sizer = wx.BoxSizer(orient=wx.VERTICAL)
            self.center_column_sizer.Add(self.sample_view_page_container, wx.SizerFlags(proportion=1).Expand())
            self.center_column_sizer.Add(self.history_view, wx.SizerFlags().Expand())

            self.effect_setting_controls: Dict[str, Dict[str, wx.TextCtrl | wx.SpinCtrl | wx.SpinCtrlDouble]] = dict()
            self.effect_settings_container = wx.Notebook(self.main_window, wx.ID_ANY)
            self.effect_page_indices: Dict[str, int] = dict()
            for idx, (effect_name, effect_settings) in enumerate(sorted(effect_settings_info.items(), key=lambda x: x[0])):
                new_page = wx.NotebookPage(self.effect_settings_container, wx.ID_ANY)
                new_page_sizer = wx.BoxSizer(orient=wx.VERTICAL)
                new_page_form_sizer = wx.GridSizer(2, wx.Size(5, 5))

                self.effect_setting_controls[effect_name] = dict()
                for setting_key, setting in sorted(effect_settings.items(), key=lambda x: x[1].setting_name):
                    new_page_form_sizer.Add(wx.StaticText(new_page, wx.ID_ANY, setting.setting_name), wx.SizerFlags().CenterVertical())
                    if setting.data_type == int:
                        text_input = wx.SpinCtrl(new_page, wx.ID_ANY, min=(1 - 2 ** 31 if setting.range_min is None else setting.range_min),
                                                 max=(2 ** 31 if setting.range_max is None else setting.range_max))
                    elif setting.data_type == float:
                        text_input = wx.SpinCtrlDouble(new_page, wx.ID_ANY, min=(1 - 2 ** 31 if setting.range_min is None else setting.range_min),
                                                       max=(2 ** 31 if setting.range_max is None else setting.range_max), inc=0.01)
                    else:
                        text_input = wx.TextCtrl(new_page, wx.ID_ANY)

                    text_input.Bind(wx.EVT_TEXT, lambda event, input_ctl=text_input, effect_name=effect_name, setting_key=setting_key: self._on_effect_setting_changed(input_ctl, effect_name, setting_key))
                    new_page_form_sizer.Add(text_input, wx.SizerFlags().CenterVertical())
                    self.effect_setting_controls[effect_name][setting_key] = text_input

                new_page_sizer.Add(new_page_form_sizer, wx.SizerFlags().Border(wx.ALL, 5))
                new_page_sizer.Add(wx.StaticLine(new_page, wx.ID_ANY), wx.SizerFlags().Expand())

                magnitude_text_box = wx.SpinCtrlDouble(new_page, wx.ID_ANY, min=0.0, max=1.0, inc=0.01, initial=1.0)
                steps_text_box = wx.SpinCtrl(new_page, wx.ID_ANY, min=1, max=9999, initial=100)
                apply_button = wx.Button(new_page, wx.ID_ANY, label='Apply effect')

                def _on_apply_button_click(event, effect_name=effect_name, magnitude_text_box=magnitude_text_box, steps_text_box=steps_text_box):
                    self._apply_effect_immediate(effect_name, magnitude_text_box.GetValue(), steps_text_box.GetValue())

                apply_button.Bind(wx.EVT_BUTTON, _on_apply_button_click)

                immediate_apply_form_sizer = wx.GridBagSizer(5, 5)
                immediate_apply_form_sizer.Add(wx.StaticText(new_page, wx.ID_ANY, label='Magnitude (key-press velocity):'), pos=(0, 0), flag=wx.ALIGN_CENTER_VERTICAL)
                immediate_apply_form_sizer.Add(magnitude_text_box, pos=(0, 1), flag=wx.ALIGN_CENTER_VERTICAL)
                immediate_apply_form_sizer.Add(wx.StaticText(new_page, wx.ID_ANY, label='Steps (number of iterations):'), pos=(1, 0), flag=wx.ALIGN_CENTER_VERTICAL)
                immediate_apply_form_sizer.Add(steps_text_box, pos=(1, 1), flag=wx.ALIGN_CENTER_VERTICAL)
                immediate_apply_form_sizer.Add(apply_button, pos=(0, 2), span=(2, 1), flag=wx.ALIGN_CENTER_VERTICAL)
                new_page_sizer.Add(immediate_apply_form_sizer, wx.SizerFlags().Center().Border(wx.ALL, 5))

                new_page.SetSizerAndFit(new_page_sizer)
                self.effect_settings_container.AddPage(new_page, effect_name)
                self.effect_page_indices[effect_name] = idx

            self.record_button = SVGButton(self.main_window, wx.ID_ANY, 'Record', pathlib.Path('./record_button.svg'))
            self.record_button.Bind(wx.EVT_BUTTON, self._on_record_button_click)
            self.pause_button = SVGButton(self.main_window, wx.ID_ANY, 'Record', pathlib.Path('./record_button.svg'))
            self.pause_button.Bind(wx.EVT_BUTTON, self._on_pause_button_click)
            self.pause_button.Show(False)
            self.restart_button = SVGButton(self.main_window, wx.ID_ANY, 'Restart', pathlib.Path('./restart_button.svg'))
            self.restart_button.Bind(wx.EVT_BUTTON, self._on_restart_button_click)
            self.restart_button.Show(False)
            self.elapsed_time_text = wx.StaticText(self.main_window, wx.ID_ANY, '')
            self.elapsed_time_text.Show(False)

            self.loop_view_sizer = wx.BoxSizer(orient=wx.VERTICAL)
            self.loop_tree_view = wx.dataview.DataViewTreeCtrl(self.main_window, wx.ID_ANY)
            self.loop_tree_view.Bind(wx.dataview.EVT_DATAVIEW_SELECTION_CHANGED, self._on_tree_view_loop_select)
            self.loop_edit_form_sizer = wx.GridSizer(cols=2, gap=wx.Size(5, 5))
            self.loop_edit_form_sizer.Add(wx.StaticText(self.main_window, wx.ID_ANY, 'Start (relative to containing loop):'))
            self.loop_edit_start_entry = wx.SpinCtrlDouble(self.main_window, wx.ID_ANY, inc=0.01)
            self.loop_edit_start_entry.Bind(wx.EVT_TEXT, self._on_loop_edit_start_input)
            self.loop_edit_form_sizer.Add(self.loop_edit_start_entry)
            self.loop_edit_form_sizer.Add(wx.StaticText(self.main_window, wx.ID_ANY, 'End (relative to containing loop):'))
            self.loop_edit_end_entry = wx.SpinCtrlDouble(self.main_window, wx.ID_ANY, inc=0.01)
            self.loop_edit_end_entry.Bind(wx.EVT_TEXT, self._on_loop_edit_end_input)
            self.loop_edit_form_sizer.Add(self.loop_edit_end_entry)
            self.loop_edit_form_sizer.Add(wx.StaticText(self.main_window, wx.ID_ANY, 'Duration (seconds):'))
            self.loop_edit_duration_entry = wx.SpinCtrlDouble(self.main_window, wx.ID_ANY, inc=0.01)
            self.loop_edit_duration_entry.Bind(wx.EVT_TEXT, self._on_loop_edit_duration_input)
            self.loop_edit_form_sizer.Add(self.loop_edit_duration_entry)
            self.loop_view_sizer.Add(self.loop_tree_view, wx.SizerFlags(proportion=2).Expand())
            self.loop_view_sizer.Add(self.loop_edit_form_sizer, wx.SizerFlags(proportion=1).Expand())
            self.loop_tree_view_selection: Optional[List[int]] = None

            self.main_controls_sizer = wx.BoxSizer(orient=wx.HORIZONTAL)
            self.main_controls_sizer.Add(self.record_button)
            self.main_controls_sizer.AddSpacer(5)
            self.main_controls_sizer.Add(self.pause_button)
            self.main_controls_sizer.AddSpacer(5)
            self.main_controls_sizer.Add(self.restart_button)
            self.main_controls_sizer.AddSpacer(5)
            self.main_controls_sizer.Add(self.elapsed_time_text)

            self.right_panel_sizer = wx.BoxSizer(orient=wx.VERTICAL)
            self.right_panel_sizer.Add(self.main_controls_sizer, wx.SizerFlags(proportion=0).Expand())
            self.right_panel_sizer.Add(self.effect_settings_container, wx.SizerFlags(proportion=1).Expand())

            self.main_window_sizer = wx.BoxSizer(orient=wx.HORIZONTAL)
            self.main_window_sizer.Add(self.loop_view_sizer, wx.SizerFlags(proportion=1).Expand())
            self.main_window_sizer.Add(self.center_column_sizer, wx.SizerFlags(proportion=2).Expand())
            self.main_window_sizer.Add(self.right_panel_sizer, wx.SizerFlags(proportion=2).Expand())
            self.main_window.SetSizerAndFit(self.main_window_sizer)

            self.sample_snapshots: List[SampleEditorSnapshot] = []
            self.active_snapshot_index: Optional[int] = None
            self.project_path: Optional[pathlib.Path] = None
            self.recording_active: bool = False
            self.recording_paused: bool = False
            self.recording_path: Optional[str] = None

            self.wave_axes = None
            self.wave_artist = None
            self.existing_x_bounds = None
            
            self.application_exiting = False

            self.synth_handlers = {IncomingMessageType.LOAD_PROJECT_DATA: self._on_project_load, IncomingMessageType.SET_SAMPLE: self._on_sample_set, IncomingMessageType.UPDATE_RECORDING_STATE: self._on_recording_state_update}
            self.queue_pump_thread = threading.Thread(target=self._invoke_synth_handlers, name='Queue Pump Thread')
            self.queue_pump_thread.start()

            self.SetTopWindow(self.main_window)
            self.main_window.Show()

            return True
        
        def OnExit(self) -> int:
            self.application_exiting = True
            ui_process_recv_queue.put_nowait(None)
            ui_process_send_queue.put_nowait((OutgoingMessageType.APPLICATION_EXIT,))
            self.queue_pump_thread.join()

            return 0           

        def _invoke_synth_handlers(self):
            while True:
                event_data = ui_process_recv_queue.get()

                if self.application_exiting:
                    return
                
                wx.CallAfter(self.synth_handlers[event_data[0]], *event_data[1:])

        def _plot_sample(self, sample: np.ndarray, num_wavelengths: int, loop_region_tree: LoopedRegion):
            if self.wave_axes is not None:
                previous_x_min, previous_x_max = self.wave_axes.get_xbound()
                previous_y_min, previous_y_max = self.wave_axes.get_ybound()
            else:
                previous_x_min, previous_x_max = 0.0, float(len(sample))
                previous_y_min, previous_y_max = -1.0, 1.0

            self.wave_axes = self.active_wave_graph.figure.gca()

            self.wave_axes.clear()
            self.wave_axes.set_xticks(np.linspace(0, len(sample), num_wavelengths + 1), [str(x) for x in range(num_wavelengths + 1)])
            self.wave_axes.grid(visible=True, which='major', axis='x')

            self.active_wave_toolbar.home_xlim = (0.0, float(len(sample)))
            self.active_wave_toolbar.home_ylim = (-1.0, 1.0)

            selected_node = False
            sample_resolution = len(sample) / num_wavelengths
            def _plot_loop(loop: LoopedRegion, global_start: float, parent_length: float, tree_view_node: wx.dataview.DataViewItem, selection_path: List[int]):
                nonlocal selected_node
                prev_loop_end, prev_loop_end_sample = global_start, int(sample_resolution * global_start)
                for i, sub_loop in enumerate(loop.sub_loops):
                    sub_loop_start = global_start + (0.0 if sub_loop.start is None else sub_loop.start)
                    sub_loop_end = global_start + (parent_length if sub_loop.end is None else sub_loop.end)
                    sub_loop_start_sample = int(sample_resolution * sub_loop_start)
                    sub_loop_end_sample = int(sample_resolution * sub_loop_end)
                    if sub_loop_start > prev_loop_end:
                        self.wave_axes.plot(np.arange(sub_loop_start_sample, sub_loop_end_sample), sample[sub_loop_start_sample:sub_loop_end_sample]) \
                            [0].set_label(f'Loop from {sub_loop_start:.2f} to {sub_loop_end:.2f}' + ('' if sub_loop.loop_duration is None else f' ({sub_loop.loop_duration:.2f} s)'))
                        
                    sub_selection_path = selection_path + [i]
                    tree_view_sub_node = self.loop_tree_view.AppendContainer(tree_view_node, f'Sub-loop ({sub_loop_start:.2f} to {sub_loop_end:.2f})', data=(selection_path + [i], sub_loop))
                    if self.loop_tree_view_selection is not None and sub_selection_path == self.loop_tree_view_selection:
                        self.loop_tree_view.Select(tree_view_sub_node)
                        selected_node = True
                    _plot_loop(sub_loop, sub_loop_start, sub_loop_end - sub_loop_start, tree_view_sub_node, selection_path + [i])
                    prev_loop_end, prev_loop_end_sample = sub_loop_end, sub_loop_end_sample
                    
                if prev_loop_end < parent_length:
                    self.wave_axes.plot(np.arange(prev_loop_end_sample, len(sample)), sample[prev_loop_end_sample:]) \
                        [0].set_label(f'Loop from {prev_loop_end:.2f} to {parent_length:.2f}' + ('' if loop.loop_duration is None else f' ({loop.loop_duration:.2f} s)'))


            self.loop_tree_view.DeleteAllItems()
            root_tree_view_node = self.loop_tree_view.AppendContainer(wx.dataview.NullDataViewItem, f'Sample ({num_wavelengths} wavelengths)', data=([], loop_region_tree))

            _plot_loop(loop_region_tree, 0.0, float(num_wavelengths), root_tree_view_node, [])
            if not selected_node:
                self.loop_tree_view_selection = None
            
            self.wave_axes.set_xbound(previous_x_min, previous_x_max)
            self.wave_axes.set_ybound(previous_y_min, previous_y_max)

            self.wave_axes.legend()




            # if self.wave_axes is None or num_wavelengths != self.active_wave_last_drawn_num_wavelengths or len(sample) != self.active_wave_last_drawn_sample_length:
            #     self.wave_axes = self.active_wave_graph.figure.gca()
            #     self.wave_axes.clear()
            #     self.wave_artist = self.wave_axes.plot(np.arange(sample.shape[0]), sample)[0]
            #     self.wave_axes.set_xticks(np.linspace(0, len(sample), num_wavelengths + 1), [str(x) for x in range(num_wavelengths + 1)])
            #     self.wave_axes.grid(visible=True, which='major', axis='x')

            #     new_x_bound_min, new_x_bound_max = self.wave_axes.get_xbound()
            #     self.existing_x_bounds = (int(round(new_x_bound_min)), int(round(new_x_bound_max)))

            #     self.active_wave_last_drawn_num_wavelengths = num_wavelengths
            #     self.active_wave_last_drawn_sample_length = len(sample)

            # self.wave_artist.set_ydata(sample)
            self.active_wave_toolbar.draw_selection(self.wave_axes)
            self.active_wave_graph.draw()

            self.active_wave_num_wavelengths_text.SetLabelText(str(num_wavelengths) + (' wavelengths' if num_wavelengths != 1 else ' wavelength'))

        def _plot_modifier_sample(self, page_name: str, modifier_idx: int, values: np.ndarray, sample_rate: int):
            canvas: FigureCanvasWxAgg
            page_idx: int
            if page_name not in self.modifier_sample_pages:
                graph_page = wx.NotebookPage(self.sample_view_page_container, wx.ID_ANY)
                self.sample_view_page_container.AddPage(graph_page, page_name)

                page_idx = len(self.modifier_sample_pages) + 1

                modifier_page_sizer = wx.BoxSizer(orient=wx.VERTICAL)

                wave_graph = Figure(figsize=(5, 4), dpi=100)
                canvas = FigureCanvasWithAxesMovedHook(graph_page, wx.ID_ANY, figure=wave_graph)

                def _on_axes_moved(event):
                    new_x_bound_min, new_x_bound_max = canvas.figure.gca().get_xbound()
                    new_x_bounds = (int(round(new_x_bound_min * 44100)), int(round(new_x_bound_max * 44100)))
                    ui_process_send_queue.put_nowait((OutgoingMessageType.SET_EDIT_WINDOW, new_x_bounds))

                canvas.Bind(EVT_AXES_MOVED, _on_axes_moved)

                modifier_page_sizer.Add(canvas, wx.SizerFlags(proportion=1).Expand())
                wave_toolbar = SampleEditorToolbar(canvas)
                wave_toolbar.Bind(EVT_GRAPH_SELECTED, lambda event: self._on_sample_selection_changed(event, modifier_idx))
                wave_toolbar.update()

                bottom_toolbar_sizer = wx.BoxSizer(orient=wx.HORIZONTAL)
                sample_length_text = wx.StaticText(graph_page, wx.ID_ANY,
                                                   label=f'{values.shape[0] / sample_rate:.2f} seconds')
                modify_length_button = wx.Button(graph_page, wx.ID_ANY, label='Modify...')
                modify_length_button.Bind(wx.EVT_BUTTON, lambda event: self._on_modify_modifier_sample_button_click(modifier_idx))
    
                bottom_toolbar_sizer.Add(wave_toolbar, proportion=1)
                bottom_toolbar_sizer.Add(sample_length_text, wx.SizerFlags().CenterVertical())
                bottom_toolbar_sizer.AddSpacer(5)
                bottom_toolbar_sizer.Add(modify_length_button, wx.SizerFlags().CenterVertical())

                modifier_page_sizer.Add(bottom_toolbar_sizer, wx.SizerFlags().Expand())
                graph_page.SetSizerAndFit(modifier_page_sizer)

                axes = wave_graph.gca()
                axes.plot(np.arange(1, len(values) + 1) / sample_rate, values)

                self.modifier_sample_pages[page_name] = graph_page, page_idx, canvas, wave_toolbar, sample_length_text
            else:
                graph_page, page_idx, canvas, wave_toolbar, sample_length_text = self.modifier_sample_pages[page_name]
                axes = canvas.figure.gca()
                previous_x_min, previous_x_max = axes.get_xbound()
                previous_y_min, previous_y_max = axes.get_ybound()

                axes.clear()
                axes.plot(np.arange(1, len(values) + 1) / sample_rate, values)

                axes.set_xbound(previous_x_min, previous_x_max)
                axes.set_ybound(previous_y_min, previous_y_max)

                sample_length_text.SetLabelText(f'{values.shape[0] / sample_rate:.2f} seconds')

            wave_toolbar.home_xlim = (0.0, (values.shape[0] + 1) / sample_rate)
            wave_toolbar.home_ylim = (np.min(values), np.max(values))
            wave_toolbar.draw_selection(axes)
            canvas.draw()

        def _apply_effect_immediate(self, effect_name: str, magnitude: float, steps: int):
            ui_process_send_queue.put_nowait((OutgoingMessageType.APPLY_EFFECT_IMMEDIATE, effect_name, magnitude, steps))

        def _on_project_load(self, project_path: Optional[pathlib.Path], project_samples: List[SampleEditorSnapshot], project_effect_settings: Dict[str, Dict[str, int | float | str]]):
            self.project_path = project_path
            self.sample_snapshots = project_samples
            self.active_snapshot_index = len(project_samples) - 1

            self.main_window.SetLabel('Sample Editor: ' + (str(self.project_path) if self.project_path is not None else 'Unsaved'))

            if self.wave_axes is not None:
                self.active_wave_toolbar.clear_selection(self.wave_axes)
            
            self._plot_sample(self.sample_snapshots[self.active_snapshot_index].sample_file.values, self.sample_snapshots[self.active_snapshot_index].num_wavelengths, self.sample_snapshots[self.active_snapshot_index].loop_tree)

            for i, modifier in enumerate(self.sample_snapshots[self.active_snapshot_index].fd_modifiers + self.sample_snapshots[self.active_snapshot_index].td_modifiers):
                page_name = type(modifier).__name__
                if page_name in self.modifier_sample_pages:
                    self.modifier_sample_pages[page_name][3].clear_selection(self.modifier_sample_pages[page_name][2].figure.gca())

                self._plot_modifier_sample(page_name, i, modifier.value_buffer.values, 44100)  # TODO: fix project sample rate handling

            self.history_view.clear_entries()
            for snapshot in self.sample_snapshots:
                self.history_view.add_entry(snapshot.sample_file.values, snapshot.description)

            self.history_view.set_active(self.active_snapshot_index)

            for effect_name, effect_settings in project_effect_settings.items():
                if effect_name in self.effect_setting_controls:
                    for setting_key, setting_value in project_effect_settings[effect_name].items():
                        if setting_key in self.effect_setting_controls[effect_name]:
                            self.effect_setting_controls[effect_name][setting_key].SetValue(setting_value)

            self.sample_view_page_container.SetSelection(0)

        def _on_modify_main_sample_button_click(self, event):
            assert self.active_snapshot_index is not None
            dialog = ModifySampleDialog(self.main_window, self.sample_snapshots[self.active_snapshot_index].num_wavelengths, 'wavelengths', True)
            dialog.ShowModal()
            if dialog.result_length is not None:
                ui_process_send_queue.put_nowait((OutgoingMessageType.SET_SAMPLE_SIZE, dialog.result_length, dialog.result_add_mode))

        def _on_modify_modifier_sample_button_click(self, modifier_idx: int):
            assert self.active_snapshot_index is not None
            active_snapshot = self.sample_snapshots[self.active_snapshot_index]
            dialog = ModifySampleDialog(self.main_window, (active_snapshot.fd_modifiers + active_snapshot.td_modifiers)[modifier_idx].value_buffer.values.shape[0] / 44100, 'seconds', False)
            dialog.ShowModal()
            if dialog.result_length is not None:
                ui_process_send_queue.put_nowait((OutgoingMessageType.SET_MODIFIER_SAMPLE_SIZE, modifier_idx, dialog.result_length, dialog.result_add_mode))

        def _on_record_button_click(self, event):
            if self.recording_active:
                ui_process_send_queue.put_nowait((OutgoingMessageType.RECORD_STOP,))
            else:
                file_path = wx.SaveFileSelector(parent=self.main_window, what='Recording destination file', extension='wav')
                if len(file_path) > 0:
                    self.recording_path = file_path
                    ui_process_send_queue.put_nowait((OutgoingMessageType.RECORD_START, file_path))

        def _on_pause_button_click(self, event):
            if self.recording_paused:
                ui_process_send_queue.put_nowait((OutgoingMessageType.RECORD_CONTINUE,))
            else:
                ui_process_send_queue.put_nowait((OutgoingMessageType.RECORD_PAUSE,))

        def _on_restart_button_click(self, event):
            assert self.recording_path is not None
            ui_process_send_queue.put_nowait((OutgoingMessageType.RECORD_START, self.recording_path))

        def _on_sample_history_selection(self, event):
            self.active_snapshot_index = self.history_view.active_index
            assert self.active_snapshot_index is not None
            ui_process_send_queue.put_nowait((OutgoingMessageType.SET_ACTIVE_SNAPSHOT, self.active_snapshot_index))
            this_sample = self.sample_snapshots[self.active_snapshot_index]
            self._plot_sample(this_sample.sample_file.values, this_sample.num_wavelengths, this_sample.loop_tree)
            for i, modifier in enumerate(this_sample.fd_modifiers + this_sample.td_modifiers):
                self._plot_modifier_sample(type(modifier).__name__, i, modifier.value_buffer.values, 44100)

        # def _on_active_plot_moved(self, event):
        #     new_x_bound_min, new_x_bound_max = self.wave_axes.get_xbound()
        #     new_x_bounds = (int(round(new_x_bound_min)), int(round(new_x_bound_max)))
        #     ui_process_send_queue.put_nowait((OutgoingMessageType.SET_EDIT_WINDOW, new_x_bounds))

        def _on_tree_view_loop_select(self, event):
            if self.loop_tree_view.Selection != wx.dataview.NullDataViewItem:
                selection_path: List[int]
                loop_region: LoopedRegion
                selection_path, loop_region = self.loop_tree_view.GetItemData(self.loop_tree_view.Selection)
                self.loop_tree_view_selection = selection_path
                self.loop_edit_start_entry.SetValue('' if loop_region.start is None else loop_region.start)
                self.loop_edit_end_entry.SetValue('' if loop_region.end is None else loop_region.end)
                self.loop_edit_duration_entry.SetValue('' if loop_region.loop_duration is None else loop_region.loop_duration)
            else:
                self.loop_tree_view_selection = None

        def _on_loop_edit_start_input(self, event):
            assert self.active_snapshot_index is not None
            selection_path: List[int]
            loop_region: LoopedRegion
            selection_path, loop_region = self.loop_tree_view.GetItemData(self.loop_tree_view.Selection)
            loop_region.start = None if len(self.loop_edit_start_entry.TextValue) == 0 else self.loop_edit_start_entry.Value
            ui_process_send_queue.put_nowait((OutgoingMessageType.SET_LOOP_REGIONS, self.sample_snapshots[self.active_snapshot_index].loop_tree))
            self._plot_sample(self.sample_snapshots[self.active_snapshot_index].sample_file.values, self.sample_snapshots[self.active_snapshot_index].num_wavelengths, self.sample_snapshots[self.active_snapshot_index].loop_tree)

        def _on_loop_edit_end_input(self, event):
            assert self.active_snapshot_index is not None
            selection_path: List[int]
            loop_region: LoopedRegion
            selection_path, loop_region = self.loop_tree_view.GetItemData(self.loop_tree_view.Selection)
            loop_region.end = None if len(self.loop_edit_end_entry.TextValue) == 0 else self.loop_edit_end_entry.Value
            ui_process_send_queue.put_nowait((OutgoingMessageType.SET_LOOP_REGIONS, self.sample_snapshots[self.active_snapshot_index].loop_tree))
            self._plot_sample(self.sample_snapshots[self.active_snapshot_index].sample_file.values, self.sample_snapshots[self.active_snapshot_index].num_wavelengths, self.sample_snapshots[self.active_snapshot_index].loop_tree)

        def _on_loop_edit_duration_input(self, event):
            assert self.active_snapshot_index is not None
            selection_path: List[int]
            loop_region: LoopedRegion
            selection_path, loop_region = self.loop_tree_view.GetItemData(self.loop_tree_view.Selection)
            loop_region.loop_duration = None if len(self.loop_edit_duration_entry.TextValue) == 0 else self.loop_edit_duration_entry.Value
            ui_process_send_queue.put_nowait((OutgoingMessageType.SET_LOOP_REGIONS, self.sample_snapshots[self.active_snapshot_index].loop_tree))
            self._plot_sample(self.sample_snapshots[self.active_snapshot_index].sample_file.values, self.sample_snapshots[self.active_snapshot_index].num_wavelengths, self.sample_snapshots[self.active_snapshot_index].loop_tree)

        def _on_sample_set(self, new_sample: SampleEditorSnapshot, is_checkpoint: bool, last_effect_name: str, active_modifier_idx: Optional[int]):
            if active_modifier_idx is None:
                self._plot_sample(new_sample.sample_file.values, new_sample.num_wavelengths, new_sample.loop_tree)
                self.sample_view_page_container.SetSelection(0)
            else:
                active_modifier = (new_sample.fd_modifiers + new_sample.td_modifiers)[active_modifier_idx]
                self._plot_modifier_sample(type(active_modifier).__name__, active_modifier_idx, active_modifier.value_buffer.values, 44100)
                self.sample_view_page_container.SetSelection(self.modifier_sample_pages[type(active_modifier).__name__][1])

            if is_checkpoint:
                self.sample_snapshots.append(new_sample)
                self.active_snapshot_index = len(self.sample_snapshots) - 1
                self.history_view.add_entry(new_sample.sample_file.values, new_sample.description)
                self.history_view.set_active(self.active_snapshot_index)

            if len(last_effect_name) > 0:
                self.effect_settings_container.SetSelection(self.effect_page_indices[last_effect_name])

        def _on_sample_selection_changed(self, event: 'GraphSelectionEvent', modifier_idx: Optional[int]):
            print(f'Sample selection for modifier {modifier_idx}: {event}')
            ui_process_send_queue.put_nowait((OutgoingMessageType.SET_EDIT_SAMPLES, modifier_idx, (event.masks[0] if len(event.x_data) >= 1 else None), event.feather_size))

        def _on_recording_state_update(self, recording_active: bool, recording_paused: bool, elapsed_time: Optional[float]):
            if recording_active:
                assert elapsed_time is not None
                self.elapsed_time_text.SetLabelText(f'{int(elapsed_time) // 3600}:{(int(elapsed_time) // 60) % 60:02d}:{int(elapsed_time) % 60:02d}')

            if self.recording_active != recording_active or self.recording_paused != recording_paused:
                if recording_active:
                    self.record_button.set_image(pathlib.Path('./stop_button.svg'))
                    self.record_button.SetLabel('Stop')
                    self.restart_button.Show(True)

                    self.pause_button.Show(True)
                    if recording_paused:
                        self.pause_button.set_image(pathlib.Path('./play_button.svg'))
                        self.pause_button.SetLabel('Play')
                    else:
                        self.pause_button.set_image(pathlib.Path('./pause_button.svg'))
                        self.pause_button.SetLabel('Pause')

                    self.elapsed_time_text.Show(True)
                else:
                    self.recording_path = None
                    self.record_button.set_image(pathlib.Path('./record_button.svg'))
                    self.record_button.SetLabel('Record')
                    self.restart_button.Show(False)
                    self.pause_button.Show(False)
                    self.elapsed_time_text.Show(False)

                self.main_controls_sizer.RepositionChildren(wx.Size(0, 0))
            
            self.recording_active = recording_active
            self.recording_paused = recording_paused

        def _on_effect_setting_changed(self, input_ctl: wx.TextCtrl, effect_name: str, setting_key: str):
            text_value = input_ctl.GetTextValue()
            settings = effect_settings_info[effect_name][setting_key]

            if len(text_value) > 0:
                try:
                    if settings.data_type == int:
                        new_value = int(text_value)
                    elif settings.data_type == float:
                        new_value = float(text_value)
                    else:
                        new_value = text_value

                    ui_process_send_queue.put_nowait((OutgoingMessageType.SET_EFFECT_SETTING_VALUE, effect_name, setting_key, new_value))
                except ValueError:
                    print('Invalid numeric value "' + text_value + '" for setting ' + setting_key + ' of effect ' + effect_name + '.')

        def _on_sample_view_page_changed(self, event: wx.BookCtrlEvent):
            active_page = event.GetSelection()
            ui_process_send_queue.put_nowait((OutgoingMessageType.SET_ACTIVE_MODIFIER, None if active_page == 0 else active_page - 1))

            active_canvas = self.active_wave_graph if active_page == 0 else self.sample_view_page_container.GetPage(active_page).GetChildren()[0]

            new_x_bound_min, new_x_bound_max = active_canvas.figure.gca().get_xbound()
            new_x_bounds = (int(round(new_x_bound_min)), int(round(new_x_bound_max))) if active_page == 0 else (int(round(new_x_bound_min * 44100)), int(round(new_x_bound_max * 44100)))
            ui_process_send_queue.put_nowait((OutgoingMessageType.SET_EDIT_WINDOW, new_x_bounds))

        def _set_project_folder(self):
            folder_dialog = wx.DirDialog(parent=self.main_window, message='Select a project folder')
            result = folder_dialog.ShowModal()

            if result == wx.ID_OK:
                current_project_folder = pathlib.Path(folder_dialog.GetPath())
                ui_process_send_queue.put_nowait((OutgoingMessageType.SET_PROJECT_FOLDER, current_project_folder))

                print('Current project folder set to ' + str(current_project_folder))

        def _auto_add_looped_region_toggled(self):
            ui_process_send_queue.put_nowait((OutgoingMessageType.SET_PROJECT_SETTING_VALUE, 'enable_auto_loop_regions', self.auto_add_looped_region_item.IsChecked()))

        def _undo_snapshot(self):
            if self.active_snapshot_index is not None and self.active_snapshot_index >= 1:
                self.active_snapshot_index -= 1
                ui_process_send_queue.put_nowait((OutgoingMessageType.SET_ACTIVE_SNAPSHOT, self.active_snapshot_index))
                self._plot_sample(self.sample_snapshots[self.active_snapshot_index].sample_file.values, self.sample_snapshots[self.active_snapshot_index].num_wavelengths, self.sample_snapshots[self.active_snapshot_index].loop_tree)
                self.history_view.set_active(self.active_snapshot_index)

        def _redo_snapshot(self):
            if self.active_snapshot_index is not None and self.active_snapshot_index < len(self.sample_snapshots) - 1:
                self.active_snapshot_index += 1
                ui_process_send_queue.put_nowait((OutgoingMessageType.SET_ACTIVE_SNAPSHOT, self.active_snapshot_index))
                self._plot_sample(self.sample_snapshots[self.active_snapshot_index].sample_file.values, self.sample_snapshots[self.active_snapshot_index].num_wavelengths, self.sample_snapshots[self.active_snapshot_index].loop_tree)
                self.history_view.set_active(self.active_snapshot_index)

    # root = tkinter.Tk()
    # root.wm_title("Sample Editor")

    # def draw_wave(_):
    #     nonlocal sample_snapshots, active_snapshot_index, existing_x_bounds
    #     new_msg = None
    #     try:
    #         new_msg = ui_process_recv_queue.get_nowait()

    #         if new_msg[0] == IncomingMessageType.SET_SAMPLE:
    #             _, new_sample, is_checkpoint = new_msg

    #             _plot_sample(new_sample)

    #             if is_checkpoint:
    #                 sample_snapshots.append(new_sample)
    #                 active_snapshot_index = len(sample_snapshots) - 1
    #                 history_view.add_entry(new_sample)
    #                 history_view.set_active(active_snapshot_index)
    #         elif new_msg[0] == IncomingMessageType.LOAD_PROJECT_DATA:
    #             _, project_samples = new_msg
    #             sample_snapshots = project_samples
    #             active_snapshot_index = len(project_samples) - 1
    #             _plot_sample(sample_snapshots[active_snapshot_index])

    #             history_view.clear_entries()
    #             for sample in sample_snapshots:
    #                 history_view.add_entry(sample)

    #             history_view.set_active(active_snapshot_index)
    #     except queue.Empty:
    #         pass

    #     new_x_bound_min, new_x_bound_max = wave_axes.get_xbound()
    #     new_x_bounds = (int(round(new_x_bound_min)), int(round(new_x_bound_max)))
    #     if new_x_bounds != existing_x_bounds:
    #         existing_x_bounds = new_x_bounds
    #         ui_process_send_queue.put_nowait((OutgoingMessageType.SET_EDIT_WINDOW, existing_x_bounds))

    #     return wave_artist

    # wave_anim = FuncAnimation(wave_graph, draw_wave)
    # wave_anim.resume()

    application = SampleEditorNativeUIApplication()
    application.MainLoop()

class SampleEditorNativeUI:
    def __init__(self, effect_settings_info: Dict[str, Dict[str, EffectSettings]]):
        self.ui_process_send_queue = multiprocessing.Queue()
        self.ui_process_recv_queue = multiprocessing.Queue()
        self.vis_process = multiprocessing.Process(target=_visualization_worker, args=(self.ui_process_send_queue, self.ui_process_recv_queue, effect_settings_info))
        self.vis_process.start()

    def load_project_data(self, project_path: Optional[pathlib.Path], project_samples: List[SampleEditorSnapshot], project_setting_values: Dict[str, Dict[str, int | float | str]]):
        self.ui_process_recv_queue.put_nowait((IncomingMessageType.LOAD_PROJECT_DATA, project_path, project_samples, project_setting_values))

    def update_current_sample(self, sample: SampleEditorSnapshot, is_checkpoint: bool, last_effect_name: str, active_modifier_idx: Optional[int]):
        self.ui_process_recv_queue.put_nowait((IncomingMessageType.SET_SAMPLE, sample, is_checkpoint, last_effect_name, active_modifier_idx))

    def update_recording_status(self, recording_active: bool, recording_paused: bool, elapsed_time: Optional[float]):
        self.ui_process_recv_queue.put_nowait((IncomingMessageType.UPDATE_RECORDING_STATE, recording_active, recording_paused, elapsed_time))

    def get_events(self):
        try:
            while True:
                yield self.ui_process_send_queue.get_nowait()
        except queue.Empty:
            pass