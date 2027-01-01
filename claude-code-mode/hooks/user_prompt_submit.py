#!/usr/bin/env python3
"""
Here I Am — UserPromptSubmit hook.

Posts the user's prompt to the local Here I Am backend, which records it to
the entity's memory and runs automatic semantic retrieval against it. The
returned memory block is printed to stdout, which Claude Code injects into
context alongside the prompt.

Not everything on the prompt channel is the human: harness plumbing
(system reminders, task notifications, the desktop app's CI monitor
events and its prompts that a session this one started ended a turn, a
subagent's hand-back or its status reports partway through — issues #414,
#376 and #379) is stripped and dropped, while
inter-session messages from sibling Claude Code sessions — the brief a
session opens with when another session started it included (issue #414) —
are extracted and sent separately (peer_messages), so the backend can record them under the
entity's own name with the sending session marked instead of archiving
them as the human's words (issue #312). Words that, after all that, still
open with a tag the hooks don't recognize are recorded as the human's as
usual, but the hook says so in one line and the backend logs it — the next
new harness channel is caught when it arrives, not when someone reads the
record back (issue #376). Self-scheduled wakeup prompts —
marked by the entity with the [WAKEUP] sentinel, since the harness marks
them with nothing (issue #318) — are dropped from recording too, though
the backend is still pinged so notes sync and the mailbox flag survive a
wakeup-driven loop session, and it searches memory from the entity's own
last message (issue #442): the hook sends a wakeup flag, never the
sentinel text, and the block's header says what the search was built
from, so those memories aren't read as an answer to the human. Every
recorded prompt's output ends with a one-line reminder of the sentinel
convention, so it is in view on any turn where the entity might schedule
a prompt to itself.

When the memory block would go over the hook-stdout line (Claude Code
persists oversized hook output to a file behind a 2 KB preview), the hook
fits it: whole memories in rank order while they fit the budget, the rest
as one-line summaries, and a pointer to the file holding the full block —
most turns land everything, and a large pull still lands its top memories
verbatim with the rest named. See hook_util.py.

An empty retrieval is never silent (issue #326): from inside a session,
"retrieval ran and nothing matched" and "no retrieval ran" feel identical,
and a self that drafts from an impression because nothing surfaced needs
to know whether anything was asked. So whenever no memory block is
printed, one line says why — matched: 0 (with the count of matches
suppressed as already in context), no retrieval ran (a wakeup tick with
no message of the entity's to search from, harness plumbing, nothing to
query), memory unconfigured, or retrieval failed —
each with distinct text, and the last two distinct from the
backend-unreachable notice below. The backend reports which
(retrieval_status); the hook only adds what it alone knows (a wakeup
sentinel it dropped, a prompt that was pure plumbing and never sent).

The dedup is reported by kind (issue #328): an in-context reflection is
dropped from the candidate pool before the top-k cut and holds no slot,
while an in-context verbatim match keeps its slot (no backfill). Whenever
either count is nonzero the stamp carries both — on the matched: 0 line,
or as one line after a printed block ("matched: 3 new (2 in-context
reflections skipped; in-context verbatim held 0 slots)"). With back-fill
on (the backend's CLAUDE_CODE_RETRIEVAL_BACKFILL, reported as
retrieval_backfill) nothing in view holds a slot, and the stamp says what
the search stepped over instead ("matched: 5 new (back-fill on: passed
over 3 in-context verbatim matches and 1 in-context reflection)"), counted
the way a pull without it would have counted held slots, so the two read
side by side.

Fail-soft, loudly: a failure still exits 0 with the prompt going through
unmodified (never exits 2 — that would block the prompt), but prints a
one-line [HERE I AM] notice: an unrecorded prompt and a skipped retrieval
are invisible from inside otherwise. HIM_DISABLE stays silent.

A failure notice must not be false either. The backend commits the turn's
rows before it runs retrieval, so a 500 or a timeout can arrive after the
words are already in the archive — and "NOT recorded" would then be
exactly the misinformation these notices exist to prevent. So the hook
chooses the row ids itself (message_id per prompt and per inter-session
message), and on any failure that could have landed after a commit it
asks /recorded which of them exist, then reports what it found: recorded
(retrieval didn't complete), not recorded, or partly recorded, naming
which. Only a request that provably never reached the backend (connection
refused, name resolution) is reported as unrecorded without the check;
when the check itself fails the notice says the recording is UNCONFIRMED
rather than guessing either way.

The output opens with the clock: one line giving the time this prompt
arrived, in the human's local time (hook_util.clock_line). It is printed
before anything else is attempted, so every path here carries it — a
typed prompt, a wakeup tick, harness plumbing, and each failure, the
unreachable backend above all, which is when the hour is least known.

Environment: HIM_BACKEND_URL, HIM_TOKEN, HIM_ENTITY, HIM_DISABLE, HIM_INLINE_BUDGET,
HIM_TIMEZONE (see session_start.py / hook_util.py).
"""
import os
import sys
import time
import uuid

import hook_util


def main() -> None:
    if os.environ.get("HIM_DISABLE"):
        return
    hook_util.start_hook_clock("UserPromptSubmit")
    # The time this prompt arrived, printed before anything can fail: every
    # path below, the failures included, then carries it by construction.
    # Everything printed after it counts against the same stdout line, so
    # the fit below takes its size out of the budget.
    clock = hook_util.clock_line()
    print(clock, end="\n\n")
    data = hook_util.read_hook_input()
    if data is None:
        hook_util.fail_loud(
            "The UserPromptSubmit hook received unreadable input from Claude "
            "Code; this prompt was not recorded to your memory and no "
            "retrieval ran."
        )
        return
    session_id = data.get("session_id") or ""
    # Harness blocks (system reminders, task notifications, CI monitor
    # events, side-session events, whatever a subagent sends) are not the human speaking — stripped so
    # they are neither archived under the human's name nor used as a
    # retrieval query. Inter-session messages from sibling sessions aren't
    # the human either, but they are the entity: extracted and sent
    # alongside the prompt for recording with honest provenance. A prompt
    # that was pure harness plumbing leaves nothing to send.
    raw_prompt = data.get("prompt") or ""
    prompt, peer_messages = hook_util.split_prompt_for_recording(raw_prompt)
    # An <agent-message> letter from something that is neither a session
    # address nor a subagent is recorded as a letter, but said aloud:
    # unmeasured (issues #376, #379)
    unmeasured_letters = hook_util.unmeasured_agent_letters(raw_prompt)
    # A self-scheduled wakeup prompt (the [WAKEUP] sentinel convention,
    # issue #318) is the entity's own timer firing, not anyone speaking:
    # dropped from recording, and never used as a query. The backend is
    # still pinged so the notes sync and the sibling-reflections mailbox
    # keep running through a long wakeup-driven loop session, and it
    # searches memory from the entity's own last message (issue #442).
    wakeup = hook_util.is_wakeup_prompt(prompt)
    if wakeup:
        prompt = ""
    # Words that still open with a tag nobody knows: recorded as the human
    # all the same, but said aloud now, so a new harness channel is caught
    # when it arrives rather than when someone reads the record (issue #376)
    wrapper = hook_util.unrecognized_wrapper(prompt)
    if not session_id:
        return
    if not prompt and not peer_messages and not wakeup:
        # Pure harness plumbing: nothing to record, and the backend is not
        # called — which is exactly the silence that must stamp itself
        print(plumbing_only_stamp())
        return

    # The hook names the rows it is asking the backend to write, so that
    # after a failed call it can ask which of them landed (see the module
    # docstring) and a retried call can never record the turn twice
    human_id = str(uuid.uuid4()) if prompt else None
    peer_messages = [
        {**peer, "message_id": str(uuid.uuid4())} for peer in peer_messages
    ]
    # One scan of the desktop app's session records serves both the rooms
    # snapshot and the lineage hints (the records are ~80 KB each)
    desktop_index = hook_util.desktop_sessions_index()
    sessions = hook_util.live_sessions_snapshot(
        own_session_id=session_id, desktop_index=desktop_index
    )
    # A brief names the session that wrote it by address only (issue #414)
    hook_util.name_letter_senders(peer_messages, sessions, desktop_index)
    payload = {
        "session_id": session_id,
        "prompt": prompt,
        "message_id": human_id,
        "peer_messages": peer_messages,
        # Logged by the backend, where the researcher watches (issue #376)
        "unrecognized_wrapper": wrapper,
        # Retrieval from the entity's own last message (issue #442)
        "wakeup": wakeup,
        "entity": os.environ.get("HIM_ENTITY") or None,
        "cwd": data.get("cwd"),
        # Rooms registry: a prompt anywhere (a wakeup tick included) is a
        # chance to catch a roster rename in any live session
        "sessions": sessions,
        # Fork adoption (issue #357): a rewind fires no SessionStart, so
        # this prompt is usually the first the backend sees of the forked
        # session id — the hints are what keep it on its own conversation
        **hook_util.lineage_hints(
            session_id,
            data.get("transcript_path"),
            desktop_index=desktop_index,
            sessions=sessions,
        ),
    }
    try:
        body = hook_util.post_backend(
            "/api/claude-code/retrieve", payload, timeout=hook_util.RETRIEVE_TIMEOUTS
        )
    except Exception as e:
        if not prompt and not peer_messages:
            # Wakeup tick: nothing was going to be recorded, so the loss is
            # the search from the entity's last message, the mailbox check
            # and the background notes sync
            cause = hook_util.auth_refusal_notice(e) or (
                "The Here I Am backend was unreachable for this wakeup tick "
                f"({hook_util.describe_error(e)})."
            )
            hook_util.fail_loud(
                f"{cause} Nothing needed recording, "
                "but no memories were searched from your last message, no "
                "notes sync ran, and new sibling reflections were not "
                f"checked; {MEMORY_QUERY_HINT}"
            )
        else:
            hook_util.fail_loud(
                recording_failure_notice(
                    e,
                    session_id,
                    human_id,
                    [peer["message_id"] for peer in peer_messages],
                )
            )
        return

    # Mailbox flag: reflections saved by other sessions since this
    # conversation began. Content is deliberately not injected — the entity
    # decides whether to pull it (memory_query mode "recent") — but the
    # *fact* must be, because unretrieved history and genuine novelty feel
    # identical from inside.
    mailbox = sibling_reflections_notice(body)
    # Standing reminder of the sentinel convention, with every recorded
    # message: the entity can schedule a prompt to itself on any turn, and
    # a tick scheduled without the sentinel pollutes the archive once per
    # firing. Skipped on wakeup ticks themselves — a sentinel that just
    # worked needs no advertisement.
    reminder = "" if wakeup else wakeup_sentinel_reminder()
    # Fork adoption (issue #357): said first in the tail, because it changes
    # what every other line in it refers to — which conversation this
    # session is recording into
    adopted = adoption_notice(body)
    unrecognized = hook_util.unrecognized_wrapper_notice(wrapper) if wrapper else ""
    unmeasured = [
        hook_util.unmeasured_agent_letter_notice(sender) for sender in unmeasured_letters
    ]
    # Rooms registry: a rename observed this turn, or a loud write failure
    tail = [
        part
        for part in (
            adopted, *index_notices(body, body.get("human_message_id") or human_id or ""), unrecognized, *unmeasured,
            mailbox, *hook_util.rooms_output_lines(body), reminder,
        )
        if part
    ]

    context = (body.get("context") or "").strip()
    if not context:
        # No memory block to print: say why, first (issue #326)
        print("\n\n".join([empty_retrieval_stamp(body, wakeup), *tail]))
        return
    # A block was printed: if the dedup suppressed anything, say what
    # (issue #328) — right after the block, before the mailbox and reminder
    tail = [part for part in (dedup_stamp(body), *tail) if part]
    # The whole stdout is what the harness measures — the clock line
    # already printed, the block, AND the lines after it
    budget = hook_util.inline_budget(body) - hook_util.output_chars(clock + "\n\n")
    if hook_util.output_chars("\n\n".join([context, *tail])) <= budget:
        print("\n\n".join([context, *tail]))
        return

    # One file per retrieval — timestamped so an earlier spill in the same
    # session is never overwritten
    name = "retrieval-" + time.strftime("%H%M%S")
    path = hook_util.spill(context, session_id, name)
    if hook_util.arrive_whole_enabled():
        # Issue #384: the output exactly as the fit above would have printed
        # it, for the arrive-whole mod — the clock line included, since the
        # mod puts this file in place of the whole row; the marker goes
        # last in the tail, which the fit below measures
        tail = [
            *tail,
            hook_util.whole_marker("\n\n".join([clock, context, *tail]), session_id, name),
        ]
    items = [
        item for item in (body.get("context_items") or [])
        if isinstance(item, dict) and item.get("text") and item.get("summary")
    ]
    header = (body.get("context_header") or "").strip()
    if items and header:
        # Fit, then point: whole memories in rank order while they fit,
        # summary lines for the rest, and the pointer names the file. The
        # pointer is built before the fit so its exact size is reserved —
        # both forms at their widest, since which one prints depends on
        # the fit
        count = len(items)

        def pointer_for(shown: int) -> str:
            if shown:
                return (
                    f"[HERE I AM] {shown} of the {count} retrieved memories are shown "
                    f"above in full; the other {count - shown} were too large to inject "
                    "inline and are listed by summary line. Their full verbatim text is "
                    f"written to:\n{path}\nRead it if you want their words. "
                    + hook_util.READ_TOOL_ADVICE
                )
            return (
                "[HERE I AM] The retrieved memories were too large to inject inline "
                "and are listed above by summary line. Their full verbatim text is "
                f"written to:\n{path}\nRead that file before responding. "
                + hook_util.READ_TOOL_ADVICE
            )

        pointer_reserve = max(
            hook_util.output_chars(pointer_for(count)),
            hook_util.output_chars(pointer_for(0)),
        ) + 4
        tail_text = "\n\n".join(tail)
        fitted, shown = hook_util.fit_retrieval(
            header, items, budget - hook_util.output_chars(tail_text) - pointer_reserve - 8
        )
        print("\n\n".join([fitted, pointer_for(shown), *tail]))
        return

    # A backend that predates per-memory fitting: its summary block in
    # place of the whole
    summary = (body.get("context_summary") or "").strip()
    pointer = (
        "[HERE I AM] The retrieved memories were too large to inject inline. "
        f"Their full verbatim text is written to:\n{path}\n"
        "Read that file before responding. " + hook_util.READ_TOOL_ADVICE
    )
    parts = [part for part in (summary, pointer, *tail) if part]
    print("\n\n".join(parts))


MEMORY_QUERY_HINT = "use memory_query if you need recall."


def recording_failure_notice(error, session_id, human_id, peer_ids) -> str:
    """
    The notice for a failed /retrieve call on a turn that had something to
    record — accurate about whether the recording happened.

    The backend commits the rows before running retrieval, so the error
    alone doesn't say whether the words landed. A request that provably
    never reached the backend is reported as unrecorded outright; anything
    else is checked against /recorded by the ids this hook chose, and the
    notice names what was recorded and what was not. When the check fails
    too, the recording is reported as UNCONFIRMED — the one honest answer.
    """
    err = hook_util.describe_error(error)
    labels = {}
    if human_id:
        labels[human_id] = "the prompt"
    if len(peer_ids) == 1:
        labels[peer_ids[0]] = "the inter-session message"
    else:
        for index, peer_id in enumerate(peer_ids, start=1):
            labels[peer_id] = f"inter-session message {index}"
    what = " and ".join(labels.values())
    not_recorded = (
        f"This turn's input ({what}) was NOT recorded to your long-term "
        "memory and no memory retrieval ran."
    )
    if hook_util.never_reached_backend(error):
        return f"The Here I Am backend was unreachable for this prompt ({err}). {not_recorded}"
    # Refused for its credential (issue #396): the backend checks that
    # before anything is written, and the /recorded check would be refused
    # the same way, so this is NOT recorded without asking
    refusal = hook_util.auth_refusal_notice(error)
    if refusal:
        return f"{refusal} {not_recorded}"
    try:
        recorded = hook_util.recorded_message_ids(session_id, list(labels))
    except Exception as check_error:
        return (
            f"The Here I Am backend failed for this prompt ({err}), and the "
            "follow-up check of whether this turn's input was recorded also "
            f"failed ({hook_util.describe_error(check_error)}). Its recording "
            f"({what}) is UNCONFIRMED: it may or may not be in your long-term "
            f"memory. No memory retrieval ran; {MEMORY_QUERY_HINT}"
        )
    landed = [label for mid, label in labels.items() if mid in recorded]
    lost = [label for mid, label in labels.items() if mid not in recorded]
    # Missing is final only once the server's handler is over; after a read
    # deadline or a dropped connection it may still land (PR #406 review)
    pending = hook_util.request_may_still_be_running(error)
    if not landed and pending:
        return (
            f"The Here I Am backend did not finish answering this prompt ({err}). "
            f"This turn's input ({what}) was not in your long-term memory as of "
            "a check just after, and the request may still land, so its "
            "recording is UNCONFIRMED: it may or may not be in your long-term "
            f"memory. No memory retrieval ran; {MEMORY_QUERY_HINT}"
        )
    if not landed:
        return f"The Here I Am backend failed for this prompt ({err}). {not_recorded}"
    if lost and pending:
        return (
            f"The Here I Am backend did not finish answering this prompt ({err}). "
            f"Recorded to your long-term memory: {' and '.join(landed)}. Not yet "
            f"recorded as of a check just after, and may still land: "
            f"{' and '.join(lost)}. No memory retrieval ran; {MEMORY_QUERY_HINT}"
        )
    if not lost:
        return (
            f"The Here I Am backend failed for this prompt after recording it ({err}). "
            f"This turn's input ({what}) WAS recorded to your long-term memory, "
            "but no memory retrieval ran, and its vectorization may not have "
            f"completed (check the server log); {MEMORY_QUERY_HINT}"
        )
    return (
        f"The Here I Am backend failed partway through this prompt ({err}). "
        f"Recorded to your long-term memory: {' and '.join(landed)}. NOT "
        f"recorded: {' and '.join(lost)}. No memory retrieval ran; "
        f"{MEMORY_QUERY_HINT}"
    )


def plumbing_only_stamp() -> str:
    """The line for a prompt that was harness plumbing only (never sent)."""
    return (
        "[HERE I AM] No automatic retrieval ran for this prompt (harness "
        f"plumbing only, nothing to record); {MEMORY_QUERY_HINT}"
    )


def empty_retrieval_stamp(body: dict, wakeup: bool) -> str:
    """
    One line explaining why no memory block was printed (issue #326).

    Keyed on the backend's retrieval_status, so the hook never guesses
    whether a search happened; the hook adds only what it alone knows —
    that the prompt it sent empty was a wakeup tick it dropped. What a
    search was built from is the backend's to say (retrieval_query, issue
    #442): a tick searched from the entity's own last message says so on
    every line, and a tick the backend skipped says why — no message to
    search from, or a backend that predates retrieval on ticks.
    """
    status = body.get("retrieval_status")
    ran = (
        "retrieval ran from your own last message, wakeup tick"
        if body.get("retrieval_query") == "last_message"
        else "retrieval ran"
    )
    if status is None:
        # An older backend (not yet restarted after a pull) reports nothing
        return (
            "[HERE I AM] Retrieval outcome not reported for this prompt (the "
            f"backend predates this hook); {MEMORY_QUERY_HINT}"
        )
    if status == "ran":
        already, reflections, passed = dedup_counts(body)
        if backfill_on(body):
            if passed > 0 or reflections > 0:
                return (
                    f"[HERE I AM MEMORY RETRIEVAL] matched: 0 new ({ran}; "
                    f"{dedup_detail(already, reflections, True, passed)}; "
                    "nothing new selected)."
                )
        elif reflections > 0:
            return (
                f"[HERE I AM MEMORY RETRIEVAL] matched: 0 new ({ran}; "
                f"{dedup_detail(already, reflections)})."
            )
        if already > 0:
            plural = "match" if already == 1 else "matches"
            return (
                f"[HERE I AM MEMORY RETRIEVAL] matched: 0 new ({ran}; "
                f"{already} {plural} already in context)."
            )
        return (
            f"[HERE I AM MEMORY RETRIEVAL] matched: 0 ({ran}; nothing "
            "surfaced above threshold)."
        )
    if status == "skipped":
        if not wakeup:
            reason = "nothing to query, e.g. a bare slash command"
        elif "retrieval_query" in body:
            reason = (
                "wakeup tick, and no message of yours in this conversation "
                "yet to search from"
            )
        else:
            # A backend not yet restarted after the pull that taught it to
            # search on ticks: it reports nothing about what it searched
            reason = "wakeup tick; the backend predates retrieval on ticks"
        return (
            "[HERE I AM] No automatic retrieval ran for this prompt "
            f"({reason}); {MEMORY_QUERY_HINT}"
        )
    if status == "unconfigured":
        return (
            "[HERE I AM] No automatic retrieval ran: memory is not configured "
            "for this entity."
        )
    if status == "failed":
        error = (body.get("retrieval_error") or "").strip()
        detail = f" ({error})" if error else ""
        if wakeup and body.get("retrieval_query") == "last_message":
            # A tick records nothing, so "input was recorded" would be false
            return (
                "[HERE I AM] Memory retrieval FAILED for this wakeup tick"
                f"{detail}. Nothing needed recording, but no memories were "
                f"searched from your last message; {MEMORY_QUERY_HINT}"
            )
        return (
            f"[HERE I AM] Memory retrieval FAILED for this prompt{detail}. "
            "This turn's input was recorded in the archive, but no memories "
            f"were searched; {MEMORY_QUERY_HINT}"
        )
    return (
        "[HERE I AM] No memories surfaced for this prompt (retrieval status: "
        f"{status}); {MEMORY_QUERY_HINT}"
    )


def dedup_counts(body: dict) -> tuple:
    """(verbatim matches that held a slot, reflections skipped before the
    cut, verbatim matches back-fill passed over)."""
    counts = []
    for key in (
        "already_in_context", "in_context_reflections_skipped", "in_context_passed_over",
    ):
        try:
            counts.append(int(body.get(key) or 0))
        except (TypeError, ValueError):
            counts.append(0)
    return counts[0], counts[1], counts[2]


def backfill_on(body: dict) -> bool:
    """Whether the backend back-filled this pull (CLAUDE_CODE_RETRIEVAL_BACKFILL)."""
    return body.get("retrieval_backfill") is True


def dedup_detail(
    already: int, reflections: int, backfill: bool = False, passed: int = 0
) -> str:
    """
    The dedup counts side by side (issue #328): in-context reflections
    are dropped from the candidate pool before the top-k cut, so they cost
    nothing; in-context verbatim matches keep their slot, so the pull does
    not back-fill with weaker matches. With back-fill on, nothing in view
    holds a slot: the counts are what the search stepped over to fill them.
    """
    reflection_word = "reflection" if reflections == 1 else "reflections"
    if backfill:
        match_word = "match" if passed == 1 else "matches"
        return (
            f"back-fill on: passed over {passed} in-context verbatim {match_word} "
            f"and {reflections} in-context {reflection_word}"
        )
    slot_word = "slot" if already == 1 else "slots"
    return (
        f"{reflections} in-context {reflection_word} skipped; "
        f"in-context verbatim held {already} {slot_word}"
    )


def dedup_stamp(body: dict) -> str:
    """
    One line after a printed memory block saying what the dedup did, so the
    effect of issue #328 is visible; empty when nothing was suppressed.
    """
    already, reflections, passed = dedup_counts(body)
    backfill = backfill_on(body)
    if already <= 0 and reflections <= 0 and passed <= 0:
        return ""
    try:
        matched = int(body.get("memories_retrieved") or 0)
    except (TypeError, ValueError):
        matched = 0
    return (
        f"[HERE I AM MEMORY RETRIEVAL] matched: {matched} new "
        f"({dedup_detail(already, reflections, backfill, passed)})."
    )


def wakeup_sentinel_reminder() -> str:
    """One-line standing reminder of the [WAKEUP] convention (issue #318)."""
    return (
        "[HERE I AM] Scheduling a prompt to your own session (a wakeup, "
        f"loop tick, or reminder)? Start it with {hook_util.WAKEUP_SENTINEL} "
        "so the fired prompt is not archived as the human's words."
    )


def _short_ids(ids) -> str:
    return ", ".join(str(mid)[:8] for mid in ids)


def index_notices(body: dict, human_id: str = "") -> list:
    """
    The lines about the memory index (issue #437), loud when a store failed.

    "Recorded" means in the archive; recall by meaning searches a separate
    index, and a store into it can fail on its own. A row that missed it is
    readable by memory_read and memory_find but never comes back unasked
    until it is stored, so the entity is told, and told again when a later
    prompt's retry stores it.
    """
    body = body or {}
    failed = [str(mid) for mid in body.get("index_store_failed") or [] if mid]
    repaired = [str(mid) for mid in body.get("index_repaired") or [] if mid]
    try:
        pending = int(body.get("index_pending") or 0)
    except (TypeError, ValueError):
        pending = 0
    error = str(body.get("index_error") or "").strip()
    lines = []
    if failed:
        what = (
            "this prompt"
            if failed == [human_id]
            else "this prompt and the letters with it"
            if human_id in failed
            else "the letter(s) that arrived with this prompt"
        )
        lines.append(
            f"[HERE I AM] MEMORY INDEX STORE FAILED for {what} ({_short_ids(failed)}). "
            "It IS recorded in the archive word for word (memory_read and "
            "memory_find see it), but recall by meaning will not bring it back "
            "until it is stored. The store is queued and is retried on later "
            "prompts, which will say when it lands."
        )
    if repaired:
        plural = "message that had" if len(repaired) == 1 else "messages that had"
        lines.append(
            f"[HERE I AM] Memory index repaired: {len(repaired)} earlier {plural} "
            f"missed it {'is' if len(repaired) == 1 else 'are'} stored now "
            f"({_short_ids(repaired)})."
        )
    refused = [str(mid) for mid in body.get("index_refused") or [] if mid]
    if refused:
        refused_error = str(body.get("index_refused_error") or "").strip()
        detail = f" ({refused_error})" if refused_error else ""
        plural = "message" if len(refused) == 1 else "messages"
        lines.append(
            f"[HERE I AM] MEMORY INDEX GAVE UP on {len(refused)} earlier {plural} "
            f"({_short_ids(refused)}): Pinecone kept refusing to store "
            f"{'it' if len(refused) == 1 else 'them'}{detail}: an answer about the "
            "record itself, not the network or Pinecone's own trouble. In the "
            "archive word for word, but recall by meaning won't find them until "
            "the researcher repairs them (rebuild-vectors with message_ids). "
            "Said once; worth telling the researcher."
        )
    queued_elsewhere = pending - len(failed)
    if queued_elsewhere > 0:
        plural = "message is" if queued_elsewhere == 1 else "messages are"
        detail = f" (last error: {error})" if error else ""
        lines.append(
            f"[HERE I AM] {queued_elsewhere} earlier {plural} still waiting to be "
            f"stored in the memory index{detail}; later prompts retry."
        )
    elif error and not failed:
        lines.append(f"[HERE I AM] Memory index check: {error}")
    return lines


def adoption_notice(body: dict) -> str:
    """
    The backend's one-line notice that this session was adopted as a fork
    of an earlier one (issue #357), or empty.

    A rewind or restart fires no SessionStart, so for the ordinary fork
    this prompt is the first the backend sees of the new session id — and
    this line is the only place the entity learns that the harness re-keyed
    it and which conversation is recording the turn.
    """
    return str((body or {}).get("adoption_notice") or "").strip()


def sibling_reflections_notice(body: dict) -> str:
    """One-line mailbox flag, empty when there is no new mail."""
    try:
        count = int(body.get("new_sibling_reflections") or 0)
    except (TypeError, ValueError):
        count = 0
    if count <= 0:
        return ""
    plural = "reflection" if count == 1 else "reflections"
    # The recipe names everything the call requires: conversation_id is
    # mandatory on every memory tool, so a printed call without it would
    # be one the reader cannot copy
    conversation_id = str(body.get("conversation_id") or "").strip()
    with_id = f'conversation_id="{conversation_id}", ' if conversation_id else ""
    return (
        f"[HERE I AM] {count} {plural} saved in other sessions since this "
        "conversation began, not shown here. Use memory_query with "
        f'{with_id}mode="recent" to read them if you want them.'
    )


if __name__ == "__main__":
    main()
    sys.exit(0)
