"""The token economy switch, and the hint that a long conversation makes a different task cost more."""
from __future__ import annotations

import browser_ui as ui
import test_web_timeline as timeline
from freehand import session

page = timeline.page
SWITCH = "#dialog .economy-setting .switch"


def open_session(page, tmp_path):
    session.set_trust(tmp_path, True)
    page.eval("api('/api/sessions', {}).then(made => openSession(made.id)).then(() => true)")
    page.wait_for("Boolean(view.session && view.state)")


def test_off_by_default_and_applies_to_the_open_conversation(page, tmp_path):
    open_session(page, tmp_path)
    page.eval("void openSettings('defaults')")
    page.wait_for(f"document.querySelector('{SWITCH}')?.getAttribute('aria-checked') === 'false'")
    ui.click(page, SWITCH)
    page.wait_for("view.state.economy === true")
    assert session.read_settings()["economy"] is True
    ui.review_screenshots(page, "economy-setting")


def test_a_long_conversation_says_once_that_a_new_one_costs_less(page, tmp_path):
    open_session(page, tmp_path)
    notes = "[...document.querySelectorAll('.note')].filter(n => n.textContent.includes('costs less')).length"
    done = "showEvent({type: 'turn_end', status: 'replied', state: {...view.state, context_tokens: %d}}); true"
    page.eval(done % 99_000)
    assert page.eval(notes) == 0
    page.eval(done % 131_000)
    page.eval(done % 140_000)
    assert page.eval(notes) == 1
    ui.review_screenshots(page, "long-conversation")
