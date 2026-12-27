import sqlite3

import pytest
from google.genai import types

from maintenance_agent import policies, rules
from maintenance_agent.agent import MaintenanceAgent
from maintenance_agent.db import TicketStore
from maintenance_agent.llm import GeminiAgent
from maintenance_agent.schemas import Category, Priority


@pytest.fixture
def store(tmp_path):
    return TicketStore(tmp_path / "test.db")


@pytest.mark.parametrize(
    "text, category",
    [
        ("The breaker for the mixer trips on startup", Category.ELECTRICAL),
        ("Bearing noise and vibration on the fan", Category.MECHANICAL),
        ("Pressure transmitter reading is wrong", Category.SENSOR),
        ("Please look at the thing in bay 4", Category.UNKNOWN),
    ],
)
def test_rule_categories(text, category):
    assert rules.classify(text).category is category


@pytest.mark.parametrize(
    "text, priority",
    [
        ("The compressor has stopped", Priority.HIGH),
        ("Belt is worn and squealing", Priority.MEDIUM),
        ("Minor cosmetic scratch on the guard", Priority.LOW),
        ("Small seal leak, not urgent", Priority.LOW),
    ],
)
def test_rule_priorities(text, priority):
    assert rules.classify(text).priority is priority


def test_equipment_ids():
    assert rules.extract_equipment_id("pump p-101 is noisy") == "P-101"
    assert rules.extract_equipment_id("Conveyor no. 3 jammed") == "CONVEYOR-3"
    assert rules.extract_equipment_id("something is broken") is None


def test_hazard_detection_respects_negation():
    assert policies.find_hazards("There is smoke coming out") == ["smoke"]
    assert policies.find_hazards("No smoke, just a rattle") == []
    assert policies.find_hazards("Not sure why, smoke everywhere") == ["smoke"]


def test_result_is_stored(store):
    result = MaintenanceAgent(store).process("Pump P-101 bearing is grinding")
    row = store.all()[0]
    assert row["ticket_id"] == result.ticket_id
    assert (row["category"], row["equipment_id"], row["classified_by"]) == ("Mechanical", "P-101", "rules")


def test_repeat_fault_escalates_third_ticket(store):
    agent = MaintenanceAgent(store)
    priorities = [agent.process("Pump P-9 is vibrating").priority for _ in range(3)]
    assert priorities == [Priority.MEDIUM, Priority.MEDIUM, Priority.HIGH]


@pytest.mark.parametrize("bad", ["", "   ", "x" * 2001])
def test_bad_input_is_rejected_and_not_stored(store, bad):
    with pytest.raises(ValueError):
        MaintenanceAgent(store).process(bad)
    assert store.all() == []


def test_sql_injection_is_stored_as_text(store):
    text = "Sensor broken'); DROP TABLE tickets;--"
    MaintenanceAgent(store).process(text)
    assert store.all()[0]["complaint"] == text


def test_database_rejects_invalid_values(store):
    MaintenanceAgent(store).process("Sensor fault")
    with sqlite3.connect(store.path) as conn, pytest.raises(sqlite3.IntegrityError):
        conn.execute("UPDATE tickets SET priority = 'Critical'")


# --- LLM agent loop, with a scripted stand-in for the Gemini client ---

SUBMIT = {
    "category": "Mechanical", "priority": "Low", "equipment_id": "P-101",
    "summary": "Pump noise", "reasoning": "Noise points to a mechanical fault", "confidence": 0.9,
}


def turn(name, args):
    part = types.Part(function_call=types.FunctionCall(id="c1", name=name, args=args))
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[part]))]
    )


class FakeClient:
    def __init__(self, *turns):
        self.turns, self.requests = list(turns), []
        self.models = self

    def generate_content(self, *, model, contents, config):
        self.requests.append(list(contents))
        return self.turns.pop(0)


def test_agent_looks_up_history_then_submits(store):
    client = FakeClient(
        turn("get_equipment_history", {"equipment_id": "P-101"}), turn("submit_classification", SUBMIT)
    )
    result = MaintenanceAgent(store, GeminiAgent(store, client=client)).process("Pump P-101 is noisy")
    assert result.classified_by == "llm" and result.category is Category.MECHANICAL
    reply = client.requests[1][-1].parts[0].function_response
    assert reply.name == "get_equipment_history" and reply.response["count"] == 0


def test_agent_retries_after_invalid_arguments(store):
    client = FakeClient(
        turn("submit_classification", {**SUBMIT, "priority": "Critical"}),
        turn("submit_classification", SUBMIT),
    )
    result = MaintenanceAgent(store, GeminiAgent(store, client=client)).process("Pump P-101 is noisy")
    assert result.priority is Priority.LOW and result.fallback_reason is None
    assert "error" in client.requests[1][-1].parts[0].function_response.response


def test_policy_overrides_model_on_safety(store):
    client = FakeClient(turn("submit_classification", SUBMIT))
    result = MaintenanceAgent(store, GeminiAgent(store, client=client)).process("P-101 is noisy and smoking")
    assert result.priority is Priority.HIGH
    assert result.applied_policies == ["safety_hazard: smoking"]


def test_llm_failure_falls_back_to_rules(store):
    class Broken:
        def classify(self, _):
            raise TimeoutError("no network")

    result = MaintenanceAgent(store, Broken()).process("Breaker keeps tripping")
    assert result.classified_by == "rules" and result.needs_human_review
    assert result.fallback_reason.startswith("TimeoutError")


@pytest.mark.parametrize("text", [
    "No idea why but it is smoking", "I am not kidding there is smoke", "Not only smoke but flames",
    "Worker was electrocuted", "Motor is burning", "Smell of gas near the boiler",
])
def test_hazards_are_not_missed(text):
    assert policies.find_hazards(text)


@pytest.mark.parametrize("text", ["No smoke or sparks", "No sign of fire", "It isn't smoking"])
def test_clear_negations_are_respected(text):
    assert policies.find_hazards(text) == []


@pytest.mark.parametrize("text", ["The motor stopped", "Conveyor stopped working", "Conveyor is not running"])
def test_stopped_equipment_is_high(text):
    assert rules.classify(text).priority is Priority.HIGH


@pytest.mark.parametrize("text, expected", [
    ("Error E-101 on pump P-5", "P-5"),
    ("COVID-19 delayed service on motor 4", "MOTOR-4"),
    ("Alarm code E-12 showing", None),
])
def test_tags_that_are_not_machines(text, expected):
    assert rules.extract_equipment_id(text) == expected


def test_invented_equipment_id_is_dropped(store):
    client = FakeClient(turn("submit_classification", SUBMIT))  # claims P-101
    result = MaintenanceAgent(store, GeminiAgent(store, client=client)).process("The pump is noisy")
    assert result.equipment_id is None
