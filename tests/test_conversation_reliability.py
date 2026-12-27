"""Replay reported voice transcripts against an isolated persistent database."""

import time
import unittest
import uuid
from unittest.mock import patch
from pathlib import Path

from jitai_voice.agent import VoiceAgent, speech_boundary, relevant_tool_schemas
from jitai_voice.builtin_tools import build_registry
from jitai_voice.local_intent import is_alarm_dismissal, local_intent
from jitai_voice.memory import ConversationMemory
from jitai_voice.llm import OpenAICompatibleLLM, local_ollama_url
from jitai_voice.manager import AgentManager
from jitai_voice.organizer import OrganizerStore
from jitai_voice.profile import ProfileStore, explicit_profile_fields


class NoModel:
    async def stream(self, *args, **kwargs):
        raise AssertionError("A clear local request reached the language model")
        yield


class DishonestModel:
    async def stream(self, *args, **kwargs):
        yield {"choices": [{"delta": {"content": "Your task has been updated successfully."}}]}


class TranscriptReplay(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.path = Path(__file__).resolve().parent / f"replay-{uuid.uuid4().hex}.sqlite3"
        self.memory = ConversationMemory(self.path)
        self.store = OrganizerStore(self.path)
        self.profile = ProfileStore(self.path)
        self.spoken = []
        self.agent = VoiceAgent(NoModel(), self.memory, build_registry(self.store, self.profile),
                                on_sentence=self.spoken.append, profile=self.profile)

    def tearDown(self):
        self.profile.close()
        self.store.close()
        self.memory.close()
        for suffix in ("", "-wal", "-shm"):
            target = Path(str(self.path) + suffix)
            target.resolve().relative_to(Path(__file__).resolve().parent)
            target.unlink(missing_ok=True)

    async def test_compound_profile_correction_survives_restart(self):
        await self.agent.turn("Then take my profile details")
        await self.agent.turn("So my name is Raul, I am 21 years old. I am a 5L engineering student.")
        await self.agent.turn("No, no, my name is Rahul. I am a final year engineering student.")
        self.profile.close()
        self.profile = ProfileStore(self.path)
        saved = self.profile.snapshot()
        self.assertEqual((saved["name"], saved["age"], saved["occupation"]),
                         ("Rahul", 21, "final year engineering student"))
        self.assertEqual(saved["onboarding_step"], "done")

    async def test_delete_explicit_id_and_no_space_id(self):
        for request in ("Please delete task 1.", "Delete task1 read book at 2pm."):
            self.store.create_task("read book at 2 p.m. October 17")
            response = await self.agent.turn(request)
            self.assertIn("Completed task 1", response)
            self.assertEqual(self.store.list_task(), "You have no tasks.")
            self.assertIn("Completed task 1", await self.agent.turn("Are you done?"))

    async def test_remove_single_reference_but_clarify_multiple(self):
        self.store.create_task("read book")
        self.store.create_task("buy milk")
        response = await self.agent.turn("Please remove this task from my task list.")
        self.assertIn("Which task ID", response)
        self.assertEqual(self.store.db.execute("SELECT count(*) FROM tasks").fetchone()[0], 2)
        await self.agent.turn("number two")
        self.assertIsNone(self.store.db.execute("SELECT id FROM tasks WHERE id = 2").fetchone())
        await self.agent.turn("Please remove this task from my task list.")
        self.assertEqual(self.store.list_task(), "You have no tasks.")

    async def test_set_task_and_repeated_correction_create_once(self):
        await self.agent.turn("Set a task for sleeping at 2pm tomorrow.")
        await self.agent.turn("I told to create a new task for sleeping at 2pm tomorrow.")
        rows = self.store.db.execute("SELECT description, due_at FROM tasks").fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["description"], "sleeping at 2pm tomorrow")
        self.assertIsNotNone(rows[0]["due_at"])
        await self.agent.turn("Are you done?")
        self.assertNotIn("Yes, I'm finished", self.spoken[-1])

    async def test_timer_followup_reads_expired_state(self):
        await self.agent.turn("Set in timer for 15 second.")
        self.store.due_events(now=time.time() + 16)
        self.assertEqual(await self.agent.turn("the timer."), "There are no active timers.")

    async def test_unexecuted_mutation_never_speaks_model_success(self):
        self.store.create_task("read book")
        self.agent.llm = DishonestModel()
        response = await self.agent.turn("Please update task1.")
        self.assertIn("couldn't make that change", response)
        self.assertEqual(self.spoken, [response])
        self.assertEqual(self.store.db.execute("SELECT description FROM tasks").fetchone()[0], "read book")

    async def test_negation_preserves_task(self):
        self.store.create_task("read book")
        await self.agent.turn("Don't delete task 1.")
        self.assertEqual(self.store.db.execute("SELECT count(*) FROM tasks").fetchone()[0], 1)

    def test_alarm_dismissal_accepts_mangled_wake_without_other_commands(self):
        for phrase in ("Charviz, Dismiss!", "H.I.V. Stop", "H.R.B. Stop", "Jarvis stop", "Stop the drum"):
            self.assertTrue(is_alarm_dismissal(phrase), phrase)
        for phrase in ("Don't stop the alarm", "Stop the timer", "Please delete task 1"):
            self.assertFalse(is_alarm_dismissal(phrase), phrase)

    def test_log_task_creation_variants_parse_locally(self):
        for text in ("Set a task for sleeping at 2pm, October 21.",
                     "I told to create a new task for sleeping at 2pm, October 21st."):
            self.assertIsNotNone(local_intent(text), text)

    def test_non_profile_statements_are_not_saved_as_age_or_work(self):
        self.assertEqual(explicit_profile_fields("I'm 21 minutes late. I am a little tired."), {})
        self.assertEqual(explicit_profile_fields("Don't call me Raul."), {})

    async def test_profile_greeting_does_not_become_name(self):
        self.agent.startup_prompt()
        self.assertIsNone(self.agent._profile_reply("Hello, long time no see."))
        self.assertIsNone(self.profile.snapshot()["name"])

    async def test_timed_task_stays_pending_until_delivery(self):
        await self.agent.turn("Set a task for sleeping at 2pm tomorrow.")
        due = self.store.db.execute("SELECT due_at FROM tasks").fetchone()[0]
        events = self.store.due_events(now=due + 1)
        self.assertEqual([event[0] for event in events], ["task"])
        self.assertIsNone(self.store.db.execute("SELECT reminded_at FROM tasks").fetchone()[0])
        self.store.mark_task_announced(events[0][1])
        self.assertEqual(self.store.due_events(now=due + 2), [])

    async def test_ambiguous_hyphen_time_never_creates_task(self):
        response = await self.agent.turn("Create a new task for 2-5 p.m. tomorrow to go to sleep")
        self.assertIn("ambiguous", response)
        self.assertEqual(self.store.list_task(), "You have no tasks.")
        response = await self.agent.turn("2 o'clock 5 minutes")
        self.assertIn("Nothing has been changed", response)
        self.assertEqual(self.store.list_task(), "You have no tasks.")

    async def test_spoken_exact_time_creates_correct_reminder(self):
        from datetime import datetime
        await self.agent.turn("Create a task for sleeping at two oh five PM tomorrow")
        due = self.store.db.execute("SELECT due_at FROM tasks").fetchone()[0]
        self.assertEqual(datetime.fromtimestamp(due).strftime("%H:%M"), "14:05")

    async def test_created_tasks_transcript_executes_locally(self):
        await self.agent.turn("created tasks for sleeping at 2 p.m. tomorrow")
        self.assertEqual(self.store.db.execute("SELECT count(*) FROM tasks").fetchone()[0], 1)

    async def test_unprompted_model_action_claim_is_blocked(self):
        self.agent.llm = DishonestModel()
        response = await self.agent.turn("Tell me something")
        self.assertIn("No saved change", response)
        self.assertEqual(self.spoken, [response])

    async def test_calorie_followup_cannot_use_invalid_formula(self):
        self.memory.add_turn("How many calories should I eat?", "Eat 10 to 35% of your body weight.")
        response = await self.agent.turn("I am 94 kg heavy. How much should I eat to lose half a kg?")
        self.assertIn("incorrect", response)
        self.assertIn("Weight alone", response)
        response = await self.agent.turn("half a kg")
        self.assertNotIn("500 grams", response)

    async def test_calorie_web_followup_uses_topic_and_prints_sources(self):
        queries = []
        @self.agent.tools.register("search_web", "search", {"type": "object", "properties": {"query": {"type": "string"}}})
        async def search(query):
            queries.append(query)
            return "Web results: NIDDK Body Weight Planner Source: https://www.niddk.nih.gov/bwp"
        self.memory.add_turn("How many calories should I eat?", "Weight alone isn't enough.")
        response = await self.agent.turn("search web about this and find out")
        self.assertIn("site.niddk.nih.gov", queries[0])
        self.assertIn("NIDDK", response)

    async def test_ordinary_response_streams_before_generation_finishes(self):
        spoken = self.spoken
        class StreamingModel:
            async def stream(self, *args, **kwargs):
                yield {"choices": [{"delta": {"content": "Python uses objects. "}}]}
                assert spoken == ["Python uses objects."]
                yield {"choices": [{"delta": {"content": "They hold data."}}]}
        self.agent.llm = StreamingModel()
        await self.agent.turn("Explain Python objects")
        self.assertEqual(self.spoken, ["Python uses objects.", "They hold data."])

    def test_decimal_not_split_during_streaming(self):
        self.assertIsNone(speech_boundary("The value is 2585."))
        self.assertIsNone(speech_boundary("The value is 2585.54"))

    async def test_invalid_task_clock_does_not_silently_drop_reminder(self):
        response = await self.agent.turn("Create a task to sleep at 2:75 PM tomorrow")
        self.assertIn("valid time", response)
        self.assertEqual(self.store.list_task(), "You have no tasks.")

    async def test_transport_stream_delivers_ordered_tokens_and_finishes(self):
        class Response:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def __iter__(self):
                yield b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n'
                yield b'data: {"choices":[{"delta":{"content":" there"}}]}\n'
                yield b'data: [DONE]\n'
        client = OpenAICompatibleLLM("http://localhost/v1", "test", "")
        with patch("jitai_voice.llm.urlopen", return_value=Response()):
            tokens = [event["choices"][0]["delta"]["content"] async for event in client.stream([])]
        self.assertEqual(tokens, ["Hello", " there"])

    async def test_dnd_holds_timer_across_restart_and_catches_up_once(self):
        manager = AgentManager(self.store)
        await self.agent.turn("do not disturb")
        self.store.set_timer(1, "tea")
        events = self.store.due_events(now=time.time() + 2)
        self.assertTrue(manager.hold(events[0]))
        manager = AgentManager(self.store)
        self.assertEqual(manager.mode, "dnd")
        response = await self.agent.turn("wake up")
        self.assertIn("tea", response)
        self.assertEqual(manager.mode, "normal")
        self.assertEqual(manager.catch_up(), "There are no held reminders.")

    async def test_backlog_drops_deleted_or_rescheduled_tasks(self):
        manager = AgentManager(self.store)
        await self.agent.turn("Create a task to read at 2 PM tomorrow")
        due = self.store.db.execute("SELECT due_at FROM tasks").fetchone()[0]
        event = self.store.due_events(now=due + 1)[0]
        manager.hold(event)
        self.store.delete_task(task_id=1)
        self.assertEqual(manager.catch_up(), "There are no held reminders.")
        self.assertFalse(manager.hold(("alarm", 1, "wake")))

    async def test_backlog_batches_without_losing_overflow(self):
        manager = AgentManager(self.store)
        for index in range(7):
            self.store.set_timer(1, f"tea {index}")
        for event in self.store.due_events(now=time.time()+2):
            manager.hold(event)
        self.assertIn("2 more held events", manager.catch_up())
        self.assertIn("tea 6", manager.catch_up())
        self.assertEqual(manager.catch_up(), "There are no held reminders.")

    async def test_log_deletes_all_requested_ids(self):
        self.store.create_task("sleep")
        self.store.create_task("gym")
        response = await self.agent.turn("Please delete task 1 and task 2")
        self.assertEqual(response, "Deleted tasks 1, 2.")
        self.assertEqual(self.store.list_task(), "You have no tasks.")

    async def test_bulk_delete_all_in_long_request(self):
        self.store.create_task("sleep")
        self.store.create_task("gym")
        response = await self.agent.turn("I have an issue with you. Please cancel all the tasks I have.")
        self.assertEqual(response, "Deleted tasks 1, 2.")

    async def test_multi_delete_missing_id_is_atomic(self):
        self.store.create_task("sleep")
        response = await self.agent.turn("Delete task 1 and task 2")
        self.assertIn("Nothing changed", response)
        self.assertIn("sleep", self.store.list_task())

    async def test_bulk_delete_negation_preserves_records(self):
        self.store.create_task("sleep")
        await self.agent.turn("Don't cancel all my tasks")
        self.assertIn("sleep", self.store.list_task())

    async def test_thanks_after_task_does_not_wait_for_model(self):
        await self.agent.turn("Create a task to read")
        self.assertEqual(await self.agent.turn("Thank you."), "You're welcome.")
        schemas = relevant_tool_schemas(self.agent.tools.schemas, "The octopus must be very thin.", self.memory.recent())
        self.assertEqual(schemas, [])

    async def test_short_conversation_after_task_streams(self):
        await self.agent.turn("Create a task to read")
        spoken = self.spoken
        spoken.clear()
        class Model:
            async def stream(self, messages, tools=None):
                assert tools is None
                yield {"choices": [{"delta": {"content": "An octopus is flexible. "}}]}
                assert spoken == ["An octopus is flexible."]
                yield {"choices": [{"delta": {"content": "It can fit through small gaps."}}]}
        self.agent.llm = Model()
        await self.agent.turn("The octopus must be very thin")

    def test_local_ollama_avoids_ipv6_fallback_only_for_default_port(self):
        self.assertEqual(local_ollama_url('http://localhost:11434/v1'), 'http://127.0.0.1:11434/v1')
        for url in ('https://example.com/v1', 'http://localhost:8000/v1', 'http://[::1]:11434/v1'):
            self.assertEqual(local_ollama_url(url), url)

    def test_first_chunk_uses_natural_clause_without_splitting_number(self):
        value = "You could tell your friend how you feel, and ask to catch up soon."
        self.assertEqual(value[:speech_boundary(value, first_chunk=True)],
                         "You could tell your friend how you feel,")
        self.assertIsNone(speech_boundary('The current numerical value is roughly 1234.56', first_chunk=True))

    def test_whisper_uses_deterministic_decode_without_temperature_retries(self):
        from jitai_voice.speech import WhisperRecognizer
        from types import SimpleNamespace
        recognizer = WhisperRecognizer.__new__(WhisperRecognizer)
        recognizer.beam_size = 2
        class Model:
            def transcribe(self, audio, **kwargs):
                self.options = kwargs
                return iter([SimpleNamespace(text=' Hello Rahul. ')]), None
        recognizer.model = Model()
        self.assertEqual(recognizer.transcribe([]), 'Hello Rahul.')
        self.assertEqual(recognizer.model.options['temperature'], 0.0)
        self.assertEqual(recognizer.model.options['beam_size'], 2)

    def routine_fixture(self, policy='remind', start='07:00', end=None, days='daily'):
        from datetime import datetime
        from zoneinfo import ZoneInfo
        routines = self.agent.tools.routines
        routines.propose('breakfast' if policy!='wake' else 'waking up',start,days,policy,end)
        self.assertIn('Saved routine',routines.confirm())
        self.store.db.execute('UPDATE schedule_items SET effective_from=1')
        self.store.db.commit()
        now = datetime(2026,10,23,7,1,tzinfo=ZoneInfo('Asia/Kolkata')).timestamp()
        return routines,now

    async def test_routine_requires_confirmation_and_survives_restart(self):
        await self.agent.turn('Add routine lunch at one PM daily remind me')
        self.assertIn('No recurring',self.agent.tools.routines.listing())
        await self.agent.turn('confirm routine')
        from jitai_voice.routines import RoutineStore
        routines = RoutineStore(self.store)
        self.assertIn('13:00',routines.listing())
        self.assertIn('remind',routines.listing())

    async def test_guided_setup_skips_and_confirms_one_at_a_time(self):
        await self.agent.turn('set up my routine')
        await self.agent.turn('skip')
        response = await self.agent.turn('seven thirty AM weekdays')
        self.assertIn('brushing',response)
        self.assertEqual(self.store.db.execute('SELECT count(*) FROM schedule_items').fetchone()[0],0)
        response = await self.agent.turn('confirm routine')
        self.assertIn('breakfast',response)
        self.assertIn('silent',self.agent.tools.routines.listing())

    def test_routine_occurrence_once_and_missing_reply_unknown(self):
        routines,now = self.routine_fixture()
        self.assertEqual(len(routines.tick(now)),1)
        self.assertEqual(routines.tick(now+10),[])
        routines.tick(now+1801)
        row = self.store.db.execute("SELECT status,reported_at FROM routine_occurrences WHERE local_date='2026-10-23'").fetchone()
        self.assertEqual(row['status'],'unknown')
        self.assertIsNone(row['reported_at'])

    def test_routine_dnd_holds_and_wake_alarm_overrides(self):
        routines,now = self.routine_fixture(policy='wake')
        self.assertEqual(routines.tick(now,available=False,dnd=True),[])
        self.assertEqual(self.store.db.execute('SELECT count(*) FROM alarms').fetchone()[0],1)
        routines.tick(now+1,dnd=True)
        self.assertEqual(self.store.db.execute('SELECT count(*) FROM alarms').fetchone()[0],1)
        self.assertEqual(len(routines.tick(now+901)),1)

    def test_routine_report_is_only_source_of_confirmation(self):
        routines,now = self.routine_fixture()
        routines.tick(now)
        row = self.store.db.execute("SELECT id,status FROM routine_occurrences WHERE local_date='2026-10-23'").fetchone()
        self.assertEqual(row['status'],'reminded')
        self.assertIn('Recorded',routines.dialog(f"occurrence {row['id']} done at 7:05 AM"))
        row = self.store.db.execute('SELECT status,reported_time FROM routine_occurrences WHERE id=?',(row['id'],)).fetchone()
        self.assertEqual((row['status'],row['reported_time']),('confirmed','07:05'))

    def test_cross_midnight_and_weekday_occurrences(self):
        routines,now = self.routine_fixture(start='22:00',end='06:00',days='weekdays')
        routines.tick(now)
        row = self.store.db.execute("SELECT planned_at,end_at FROM routine_occurrences WHERE local_date='2026-10-23'").fetchone()
        self.assertEqual(row['end_at']-row['planned_at'],8*3600)
        routines.tick(now+86400)
        self.assertEqual(self.store.db.execute("SELECT count(*) FROM routine_occurrences WHERE local_date='2026-10-24'").fetchone()[0],0)

    def test_removed_routine_retains_history_and_stops_wake_alarm(self):
        routines,now = self.routine_fixture(policy='wake')
        routines.tick(now)
        routines.remove(1)
        self.assertEqual(self.store.db.execute('SELECT count(*) FROM alarms').fetchone()[0],0)
        self.assertGreater(self.store.db.execute('SELECT count(*) FROM routine_occurrences').fetchone()[0],0)
        self.assertEqual(routines.tick(now+86400),[])

    def test_overdue_followups_batched_bounded_and_dnd_safe(self):
        from datetime import datetime
        from zoneinfo import ZoneInfo
        manager = AgentManager(self.store)
        now = datetime(2026,10,23,12,tzinfo=ZoneInfo('Asia/Kolkata')).timestamp()
        self.store.create_task('read'); self.store.create_task('gym')
        self.store.db.execute('UPDATE tasks SET due_at=?,reminded_at=?',(now-300,now-300)); self.store.db.commit()
        self.assertEqual(len(manager.task_followups(now)),2)
        self.assertEqual(manager.task_followups(now+30),[])
        self.assertEqual(len(manager.task_followups(now+121)),2)
        self.assertEqual(manager.task_followups(now+242),[])
        manager.set_mode('dnd')
        self.assertEqual(manager.task_followups(now+400),[])

    def test_routine_edit_requires_confirmation_and_retains_past_history(self):
        routines,now = self.routine_fixture()
        routines.tick(now)
        response = routines.dialog('change routine 1 to 8 AM')
        self.assertIn('Proposed change',response)
        self.assertEqual(self.store.db.execute('SELECT local_start FROM schedule_items').fetchone()[0],'07:00')
        self.assertIn('Saved',routines.dialog('confirm routine'))
        self.assertEqual(self.store.db.execute('SELECT local_start FROM schedule_items').fetchone()[0],'08:00')
        self.assertGreater(self.store.db.execute('SELECT count(*) FROM routine_occurrences').fetchone()[0],0)

    def test_wake_snooze_and_report_cancel_only_related_alarm(self):
        routines,now = self.routine_fixture(policy='wake')
        routines.tick(now)
        row = self.store.db.execute("SELECT id FROM routine_occurrences WHERE local_date='2026-10-23'").fetchone()
        self.assertIn('Snoozed',routines.dialog(f"snooze occurrence {row['id']} for 10 minutes"))
        self.assertEqual(self.store.db.execute('SELECT count(*) FROM alarms').fetchone()[0],1)
        routines.dialog(f"occurrence {row['id']} done")
        self.assertEqual(self.store.db.execute('SELECT count(*) FROM alarms').fetchone()[0],0)


if __name__ == "__main__":
    unittest.main()
