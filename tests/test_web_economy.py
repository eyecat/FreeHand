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
    # the server's order: the turn's end says nothing of its size, the state that follows it does
    done = ("showEvent({type: 'turn_end', status: '%s', summary: ''}); "
            "showEvent({type: 'idle', state: {...view.state, context_tokens: %d}}); true")
    page.eval(done % ("replied", 99_000))
    page.eval("showEvent({type: 'idle', state: {...view.state, context_tokens: 131000}}); true")     # not after a turn
    page.eval(done % ("error", 131_000))
    assert page.eval(notes) == 0
    page.eval(done % ("replied", 131_000))
    assert page.eval(notes) == 1
    page.eval(done % ("replied", 140_000))
    assert page.eval(notes) == 1
    ui.review_screenshots(page, "long-conversation")
    first = page.eval("view.session")
    open_session(page, tmp_path)
    page.wait_for(f"view.session !== {first!r}")
    page.eval(done % ("replied", 131_000))
    assert page.eval(notes) == 1                                    # once in each conversation
    page.eval(f"openSession({first!r}).then(() => true)")
    page.wait_for(f"view.session === {first!r} && Boolean(view.state)")
    page.eval(done % ("replied", 150_000))
    assert page.eval(notes) == 0                                    # and not again on coming back


def test_a_conversation_stopped_for_repeating_a_failure_counts_as_failed(page, tmp_path):
    open_session(page, tmp_path)
    page.eval("window.realApi = api; api = (path, ...rest) => path.startsWith('/api/workbench/tasks') "
              "? Promise.resolve({items: [{id: 'stuck', title: 'Stuck', project: 'No project', busy: false, "
              "updated: Date.now() / 1000, status: 'stopped_same_failure', summary: 'make failed 3 times'}]}) "
              ": realApi(path, ...rest); freehandWorkbench.open('tasks'); true")
    page.wait_for("Boolean(document.querySelector('.act-tabs [data-filter=failed]'))")
    page.eval("document.querySelector('.act-tabs [data-filter=failed]').click()")
    page.wait_for("document.querySelector('.act-now.bad')?.textContent === 'Kept failing: make failed 3 times'")
    ui.review_screenshots(page, "activity-kept-failing")
