"""Terminal composer and completion backed by saved vocabulary."""
import re
import shutil
import subprocess
import sys
from asyncio import Queue, create_task, gather, get_running_loop, sleep
from contextlib import asynccontextmanager
from itertools import cycle
from io import StringIO

from prompt_toolkit.application import Application, get_app
from prompt_toolkit.clipboard import ClipboardData
from prompt_toolkit.filters import Condition, has_focus
from prompt_toolkit.formatted_text import ANSI, to_formatted_text
from prompt_toolkit.formatted_text.utils import split_lines
from prompt_toolkit.layout import ConditionalContainer, DynamicContainer, Float, FloatContainer, HSplit, Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl, UIContent, UIControl
from prompt_toolkit.layout.menus import CompletionsMenu
from prompt_toolkit.styles import Style
from prompt_toolkit.widgets import TextArea
from rich.console import Console, Group
from rich.markdown import Markdown
from rich.rule import Rule
from rich.text import Text
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.mouse_events import MouseButton, MouseEventType

from vocab.storage import normalize


EXAMPLE_LINE = re.compile(
    r"(?im)^[ \t]*(?:(?:[-*•]|[0-9]+[.)])[ \t]+)?"
    r"\*{0,2}((?:natural English )?examples?)(?:[ \t]+[1-3])?\*{0,2}:\*{0,2}[ \t]*([^\n]*)"
)


PART_OF_SPEECH = (
    r"phrasal verb|verb phrase|noun phrase|adjective phrase|adverbial phrase|"
    r"adjective|adverb|noun|verb|preposition|pronoun|conjunction|interjection|determiner"
)


def format_lookup_body(text, expression):
    title = re.escape(expression)
    repeated_title = rf"[*_`]*{title}[*_`]*(?=[ \t\n:–—-]|$)"
    title_line = rf"(?i)^{repeated_title}[ \t]*:?[ \t]*\n+"
    text = re.sub(title_line, "", text, count=1)
    label = (
        rf"(?i)^(?:{repeated_title}[ \t:–—-]+)?"
        rf"[ \t*_(\[]*(?P<pos>{PART_OF_SPEECH})(?![\w-])"
        r"[\])_*.]*[ \t]*(?:[:–—-][ \t]*|(?=\s|$))"
    )
    match = re.match(label, text)
    if match:
        definition = text[match.end():].lstrip()
        if definition:
            return f"({match['pos'].lower()}) {definition}"
    return text


def lookup_definition(text):
    blocks = []
    end = 0
    for example in EXAMPLE_LINE.finditer(text):
        if example.start() < end:
            continue
        definition = text[end:example.start()].strip()
        if definition:
            if end:
                blocks.append(Text())
            blocks.append(Markdown(definition))
        _, sentence = example.groups()
        end = example.end()
        if not sentence:
            bullets = re.match(r"(?:\n[ \t]*)*\n[ \t]*(?:[-*•]|[0-9]+[.)])[ \t]+[^\n]+"
                               r"(?:\n[ \t]*(?:[-*•]|[0-9]+[.)])[ \t]+[^\n]+)*", text[end:])
            if bullets:
                sentence = "\n\n" + bullets[0].strip()
                end += bullets.end()
            elif text[end:].startswith("\n"):
                next_line, _, _ = text[end + 1:].partition("\n")
                if next_line.strip() and not EXAMPLE_LINE.match(next_line):
                    sentence = next_line.strip()
                    end += 1 + len(next_line)
        example_text = sentence.strip()
        if re.match(r"(?:[-*•]|[0-9]+[.)])\s", example_text):
            blocks.append(Markdown(example_text, style="bright_yellow"))
        elif example_text:
            blocks.append(Text("  • " + example_text.replace("**", "").strip("*"), style="bright_yellow"))
    definition = text[end:].strip()
    if definition:
        if end:
            blocks.append(Text())
        blocks.append(Markdown(definition))
    return Group(*blocks)


class SavedCompletion(Completer):
    def __init__(self, store):
        self.store = store

    def get_completions(self, document, complete_event):
        if not document.is_cursor_at_the_end:
            return
        prefix = document.text_before_cursor
        if prefix.startswith("/") or (not prefix.strip() and not complete_event.completion_requested):
            return
        count = 0
        for expression in self.store.recent(prefix, limit=7, ignore_spaces=True):
            if normalize(expression) == normalize(prefix):
                continue
            yield Completion(expression, start_position=-len(prefix))
            count += 1
            if count == 6:
                break


def composer_bindings(composer, testing):
    bindings = KeyBindings()
    completing = has_focus(composer) & ~testing

    @bindings.add("tab", filter=completing)
    def complete(event):
        buffer = event.current_buffer
        state = buffer.complete_state
        if state:
            buffer.apply_completion(state.current_completion or state.completions[0])
        else:
            buffer.start_completion(select_first=True)

    @bindings.add("down", filter=completing)
    def next_completion(event):
        buffer = event.current_buffer
        if buffer.complete_state:
            buffer.complete_next()
        else:
            buffer.start_completion(select_first=True)

    @bindings.add("up", filter=completing)
    def previous_completion(event):
        buffer = event.current_buffer
        if buffer.complete_state:
            buffer.complete_previous()
        else:
            buffer.start_completion(select_last=True)

    return bindings


class Transcript(UIControl):
    def __init__(self):
        self.entries = []
        self.lines = []
        self.width = None
        self.rendered = 0
        self.offset = 0

        self.top = 0
        self.anchor = self.selection_end = None
        self.dragging = False

    def reset(self):
        self.entries.clear()
        self.lines.clear()
        self.rendered = self.offset = self.top = 0
        self.clear_selection()

    def scroll(self, rows):
        self.offset = max(0, self.offset + rows)

    def clear_selection(self):
        self.anchor = self.selection_end = None
        self.dragging = False

    def selection_range(self, row, length):
        if self.anchor is None or self.selection_end is None:
            return 0, 0
        (first_row, first_col), (last_row, last_col) = sorted((self.anchor, self.selection_end))
        if not first_row <= row <= last_row:
            return 0, 0
        return first_col if row == first_row else 0, last_col + 1 if row == last_row else length

    def selected_text(self):
        if self.anchor is None or self.selection_end is None:
            return ""
        first, last = sorted((self.anchor[0], self.selection_end[0]))
        result = []
        for row in range(first, last + 1):
            text = "".join(fragment[1] for fragment in self.lines[row])
            start, end = self.selection_range(row, len(text))
            result.append(text[start:end].rstrip())
        return "\n".join(result)

    def copy_selection(self):
        text = self.selected_text()
        if not text.strip():
            return
        get_app().clipboard.set_data(ClipboardData(text))
        if sys.platform == "darwin":
            command = ["pbcopy"]
        elif sys.platform == "win32":
            command = ["clip.exe"]
        elif shutil.which("wl-copy"):
            command = ["wl-copy"]
        else:
            command = ["xclip", "-selection", "clipboard"]
        try:
            subprocess.run(command, input=text, text=True, stderr=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, timeout=1, check=True)
        except (OSError, subprocess.SubprocessError):
            pass

    def mouse_handler(self, event):
        event_type = event.event_type
        position = (self.top + event.position.y, event.position.x)
        if event_type == MouseEventType.SCROLL_UP:
            self.scroll(3)
        elif event_type == MouseEventType.SCROLL_DOWN:
            self.scroll(-3)
        elif event_type == MouseEventType.MOUSE_DOWN and event.button == MouseButton.LEFT:
            self.clear_selection()
            if position[0] < len(self.lines):
                self.anchor = position
                self.dragging = True
        elif self.dragging and event_type in {MouseEventType.MOUSE_MOVE, MouseEventType.MOUSE_UP}:
            if position[0] < len(self.lines) and position != self.anchor:
                self.selection_end = position
            elif position == self.anchor:
                self.selection_end = None
            if event_type == MouseEventType.MOUSE_UP:
                self.dragging = False
                self.copy_selection()
        else:
            return NotImplemented
        return None

    def styled_line(self, row):
        fragments = self.lines[row]
        if self.selection_end is None:
            return fragments
        length = sum(len(fragment[1]) for fragment in fragments)
        start, end = self.selection_range(row, length)
        if start == end:
            return fragments
        result = []
        column = 0
        for style, text in fragments:
            left = max(0, min(len(text), start - column))
            right = max(left, min(len(text), end - column))
            if left:
                result.append((style, text[:left]))
            if right > left:
                result.append((style + " bg:#274872 #f4f8ff", text[left:right]))
            if right < len(text):
                result.append((style, text[right:]))
            column += len(text)
        return result

    def create_content(self, width, height):
        if width != self.width:
            self.clear_selection()
            self.width = width
            self.lines.clear()
            self.rendered = 0
        if self.rendered < len(self.entries) and width > 0:
            output = StringIO()
            console = Console(file=output, width=width, force_terminal=True,
                              highlight=False, color_system="standard")
            for entry in self.entries[self.rendered:]:
                console.print(entry)
            self.lines.extend(split_lines(to_formatted_text(ANSI(output.getvalue().rstrip("\n")))))
            self.rendered = len(self.entries)
        self.offset = min(self.offset, max(0, len(self.lines) - height))
        end = len(self.lines) - self.offset
        top = max(0, end - height)
        self.top = top
        return UIContent(
            get_line=lambda i: self.styled_line(top + i), line_count=end - top, show_cursor=False,
        )


class ChoiceList(UIControl):
    def __init__(self, title, empty_message):
        self.title = title
        self.empty_message = empty_message
        self.items = []
        self.labels = {}
        self.statuses = {}
        self.selected = 0
        self.offset = 0

    @property
    def selected_item(self):
        return self.items[self.selected] if self.items else None

    def move(self, direction):
        self.selected = max(0, min(self.selected + direction, len(self.items) - 1))

    def is_focusable(self):
        return True

    def create_content(self, width, height):
        rows = max(1, height - 1)
        lines = [[("ansicyan bold", f"{self.title} ({len(self.items)})")]]
        if self.items:
            self.offset = min(self.offset, self.selected)
            self.offset = max(self.offset, self.selected - rows + 1)
            for index, item in enumerate(self.items[self.offset:self.offset + rows], self.offset):
                active = index == self.selected
                label = self.labels.get(item, item)
                row = [("reverse bold" if active else "", f"{'› ' if active else '  '}{label}")]
                status = self.statuses.get(item)
                if status and width > 4:
                    status = status[:width - 4]
                    room = width - len(status) - 1
                    prefix = row[0][1][:room - 1]
                    row = [(row[0][0], prefix.ljust(room)), ("ansicyan", status)]
                lines.append(row)
        else:
            lines.append([("dim", self.empty_message)])
        return UIContent(get_line=lambda i: lines[i], line_count=len(lines), show_cursor=False)


class SavedList(ChoiceList):
    def __init__(self, store):
        super().__init__("Saved expressions", "No saved expressions.")
        self.store = store

    def reload(self):
        selected = self.selected_item
        recent = self.store.recent()
        saved = set(recent)
        previous = set(self.items)
        self.items = [item for item in self.items if item in saved]
        self.items.extend(item for item in recent if item not in previous)
        if selected in self.items:
            self.selected = self.items.index(selected)
        else:
            self.move(0)

    def delete_selected(self):
        if self.items:
            self.store.delete(self.items[self.selected])
            self.items.pop(self.selected)
            self.move(0)


class Terminal:
    def __init__(self, store, help_text=""):
        self.submissions = Queue()
        self.transcript = Transcript()
        self.quiz_view = Transcript()
        self.saved_list = SavedList(store)
        self.model_list = ChoiceList("Models", "No model profiles.")
        self.unavailable_models = set()
        self.downloading_model = None
        self.model_error = ""
        self.browser = None
        self.status = ""
        self.erase_timer = None
        self.testing = False
        self.quiz_keys = ""
        self.quiz_hint = ""
        testing = Condition(lambda: self.testing)
        loading = Condition(lambda: bool(self.status))
        self.composer = TextArea(
            height=1, multiline=False, wrap_lines=False, prompt=self.composer_prompt,
            completer=SavedCompletion(store), complete_while_typing=~(testing | loading),
            accept_handler=self.submit, read_only=loading,
        )
        self.composer.window.always_hide_cursor = loading
        self.composer.buffer.on_text_changed += self.cancel_erase
        bindings = composer_bindings(self.composer, testing | loading)
        in_saved_list = has_focus(self.saved_list)
        in_list = in_saved_list | has_focus(self.model_list)

        def answer(event):
            self.submissions.put_nowait(event.data.casefold())

        @bindings.add("escape", filter=has_focus(self.composer) & ~(testing | loading), eager=True)
        def erase(event):
            buffer = event.current_buffer
            if self.erase_timer is not None:
                self.cancel_erase()
                buffer.reset()
            else:
                buffer.cancel_completion()
                self.erase_timer = get_running_loop().call_later(1.5, self.cancel_erase)
                event.app.invalidate()

        @bindings.add("escape", filter=has_focus(self.composer) & testing, eager=True)
        def stop_quiz(event):
            self.composer.buffer.reset()
            self.submissions.put_nowait("/stop")

        quiz_controls = has_focus(self.composer) & testing & Condition(
            lambda: not self.composer.text.startswith("/")
        )

        @bindings.add(Keys.Any, filter=quiz_controls)
        def ignore_typed_answer(event):
            pass

        @bindings.add("/", filter=quiz_controls)
        def start_command(event):
            self.composer.buffer.insert_text("/")

        for key in "oOxX1234":
            enabled = Condition(lambda key=key: (
                self.testing and key.casefold() in self.quiz_keys and not self.composer.text
            ))
            bindings.add(key, filter=has_focus(self.composer) & enabled, eager=True)(answer)

        @bindings.add("up", filter=in_list)
        @bindings.add("down", filter=in_list)
        def select(event):
            self.browser.move(-1 if event.key_sequence[0].key == "up" else 1)

        @bindings.add("d", filter=in_saved_list)
        def delete(event):
            self.saved_list.delete_selected()

        @bindings.add("escape", filter=in_list, eager=True)
        @bindings.add("q", filter=in_list)
        def back(event):
            if self.downloading_model:
                return
            self.browser = None
            event.app.layout.focus(self.composer)

        @bindings.add("enter", filter=in_list)
        def select_item(event):
            item = self.browser.selected_item
            if item is None:
                return
            if self.browser is self.model_list:
                if self.downloading_model:
                    return
                if item in self.unavailable_models:
                    self.downloading_model = item
                    self.model_error = ""
                    self.model_list.statuses[item] = "Connecting…"
                    self.submissions.put_nowait(f"/model {item}")
                    return
                item = f"/model {item}"
            back(event)
            self.submissions.put_nowait(item)

        @bindings.add("pageup", filter=~in_list)
        @bindings.add("pagedown", filter=~in_list)
        def scroll(event):
            header_rows = 0 if self.testing or not help_text else len(help_text.splitlines())
            height = max(1, self.app.output.get_size().rows - 3 - header_rows)
            direction = 1 if event.key_sequence[0].key == "pageup" else -1
            view = self.quiz_view if self.testing else self.transcript
            view.scroll(direction * height)

        @bindings.add("c-c")
        @bindings.add("c-d")
        def close(event):
            if event.key_sequence[0].key == "c-c":
                event.app.exit(result=130)
            elif self.status:
                return
            elif not self.composer.text:
                event.app.exit(result=0)
            else:
                self.composer.buffer.delete()

        transcript = Window(self.transcript, always_hide_cursor=True)
        quiz_window = Window(self.quiz_view, always_hide_cursor=True)
        list_windows = {
            self.saved_list: Window(self.saved_list, always_hide_cursor=True),
            self.model_list: Window(self.model_list, always_hide_cursor=True),
        }
        list_help = Window(FormattedTextControl(self.list_help), height=1)
        lookup_help = ConditionalContainer(
            Window(FormattedTextControl([("dim", help_text)]),
                   height=len(help_text.splitlines()), wrap_lines=False),
            filter=Condition(lambda: bool(help_text) and not self.testing and self.browser is None),
        )
        root = FloatContainer(
            HSplit([
                lookup_help,
                DynamicContainer(lambda: quiz_window if self.testing else list_windows.get(self.browser, transcript)),
                Window(FormattedTextControl(self.input_divider), height=1),
                DynamicContainer(lambda: list_help if self.browser else self.composer),
                Window(FormattedTextControl(self.divider), height=1),
            ]),
            floats=[Float(xcursor=True, ycursor=True, content=CompletionsMenu(max_height=6, scroll_offset=0),
                          allow_cover_cursor=False)],
        )
        self.app = Application(layout=Layout(root, focused_element=self.composer),
                               key_bindings=bindings, full_screen=True,
                               mouse_support=True, style=Style.from_dict({
                                   "completion-menu.completion": "noinherit #a8a8a8 bg:ansidefault",
                                   "completion-menu.completion.current": "noinherit #5fd7d7 bg:ansidefault",
                               }))

        # A bare Escape is also the prefix of terminal arrow-key sequences.
        self.app.ttimeoutlen = 0.05

    @asynccontextmanager
    async def looking_up(self):
        async def animate():
            for dots in cycle(("..", "...", ".")):
                await sleep(0.42)
                self.status = "Looking up" + dots
                self.app.invalidate()

        self.transcript.clear_selection()
        self.transcript.offset = 0
        self.status = "Looking up."
        self.app.invalidate()
        animation = create_task(animate())
        try:
            yield
        finally:
            animation.cancel()
            self.status = ""
            self.app.invalidate()
            await gather(animation, return_exceptions=True)

    def composer_prompt(self):
        if self.status:
            return [("ansicyan bold", self.status)]
        if self.testing:
            return [("ansicyan bold", self.quiz_hint), ("dim", "   Esc Back   ")]
        return [("ansicyan bold", "vocab › ")]

    def divider(self):
        return [("ansicyan", "─" * self.app.output.get_size().columns)]

    def cancel_erase(self, _buffer=None):
        if self.erase_timer is not None:
            self.erase_timer.cancel()
            self.erase_timer = None
            self.app.invalidate()

    def input_divider(self):
        hint = "Esc to erase "
        width = self.app.output.get_size().columns
        if self.erase_timer is None or width <= len(hint):
            return self.divider()
        return [("dim", hint), ("ansicyan", "─" * (width - len(hint)))]

    async def read_quiz(self, keys, hint):
        self.quiz_keys = keys
        self.quiz_hint = hint
        self.app.invalidate()
        try:
            return await self.submissions.get()
        finally:
            self.quiz_keys = ""

    def show_question(self, question, number):
        lines = question.prompt.splitlines()
        content = Text()
        for index, line in enumerate(lines):
            if index:
                content.append("\n")
            option = re.fullmatch(r"([1-4]\.) (.+)", line) if question.kind == "Multiple choice" else None
            if option:
                content.append("  " + option[1] + " ", style="bold bright_cyan")
                content.append(option[2])
            else:
                content.append(line, style="bold" if index == 0 or question.kind == "Flashcard" else "")
        self.quiz_view.reset()
        self.quiz_view.entries.append(Group(
            Rule(style="dim"),
            Text(f"{number:02d}  {question.kind}", style="bold bright_cyan"),
            Text(),
            content,
            Text(),
        ))
        self.app.invalidate()

    def quiz_message(self, message, role=None):
        styles = {"answer": "bright_yellow", "correct": "bright_green", "incorrect": "bright_red"}
        prefix, _, rest = message.partition("\n")
        feedback = Text(style="")
        if role == "answer":
            feedback.append("Answer  ", style="bold bright_yellow")
        feedback.append(prefix, style=styles.get(role, "dim"))
        if rest:
            feedback.append("\n" + rest)
        if role == "summary":
            self.write(feedback)
        else:
            self.quiz_view.entries.append(feedback)
            self.app.invalidate()

    def list_help(self):
        if self.browser is self.model_list:
            message = "↑/↓ Select   Enter Switch   Esc Back"
            if self.downloading_model:
                message = "Downloading model…"
            elif self.model_error:
                message = self.model_error
            elif self.model_list.selected_item in self.unavailable_models:
                message = "↑/↓ Select   Enter Download   Esc Back"
        else:
            message = "↑/↓ Select   Enter Lookup   d Delete   Esc Back"
        return [("ansicyan", message)]

    def open_list(self, browser):
        self.browser = browser
        self.app.layout.focus(browser)
        self.app.invalidate()

    def browse_saved(self):
        self.saved_list.reload()
        self.open_list(self.saved_list)

    def browse_models(self, availability, current):
        self.model_list.items = list(availability)
        self.model_list.selected = self.model_list.items.index(current)
        self.model_list.offset = 0
        self.unavailable_models = {profile for profile, exists in availability.items() if not exists}
        self.model_error = ""
        self.model_list.statuses = {
            profile: ("Current" if profile == current else "Installed") if exists else "Not installed"
            for profile, exists in availability.items()
        }
        self.open_list(self.model_list)

    def model_download_progress(self, profile, received, total):
        status = f"{received / 1e6:.0f} MB"
        if total:
            status = f"{min(100, received * 100 // total)}% · {status} / {total / 1e6:.0f} MB"
        if self.browser is self.model_list:
            self.model_list.statuses[profile] = status
            self.app.invalidate()

    def finish_model_download(self, profile, error=None):
        self.downloading_model = None
        if error:
            self.model_error = f"{error} · Enter Retry · Esc Back"
            self.model_list.statuses[profile] = "Download failed"
        else:
            for item, status in self.model_list.statuses.items():
                if status == "Current":
                    self.model_list.statuses[item] = "Installed"
            self.unavailable_models.discard(profile)
            self.model_list.statuses[profile] = "Current"
        self.app.invalidate()

    def lookup_heading(self, expression):
        self.write(Group(Rule(style="dim"), Text(expression, style="bold bright_cyan")))

    def submit(self, buffer):
        self.cancel_erase()
        if not self.status:
            self.submissions.put_nowait(buffer.text.strip())
        return False

    def write(self, item):
        self.transcript.clear_selection()
        self.transcript.entries.append(item)
        self.transcript.offset = 0
        self.app.invalidate()

    async def run(self, session):
        async def work():
            try:
                status = await session()
            except Exception as error:
                self.app.exit(exception=error)
            else:
                self.app.exit(result=status)

        try:
            return await self.app.run_async(pre_run=lambda: self.app.create_background_task(work()))
        finally:
            self.cancel_erase()
