"""``decide`` with a pydantic class: the answer as an instance of it."""

import enum
from typing import Literal

import pytest
from pydantic import BaseModel, Field, field_validator

from fake_backend import FakeBackend
from mlx_decision import DecisionError, DecisionModel, Result


class Priority(enum.StrEnum):
    low = "low"
    high = "high"


class Customer(BaseModel):
    tier: Literal["free", "pro"]


class Ticket(BaseModel):
    """Triage the ticket."""

    team: Literal["billing", "tech"] = Field(description="Which team?")
    priority: Priority
    urgent: bool
    severity: int = Field(ge=1, le=3)
    customer: Customer
    kind: Literal["ticket"] = "ticket"


# The fake backend weighs the first option most; a noul 0.75.
EXPECTED = Ticket(
    team="billing", priority=Priority.low, urgent=True, severity=1, customer={"tier": "free"}
)


class Recording(FakeBackend):
    def __init__(self, **options):
        super().__init__(**options)
        self.requests = []

    def score(self, request):
        self.requests.append(request)
        return super().score(request)


def test_returns_an_instance(fake_model):
    ticket = fake_model.decide("Stripe is down", Ticket)
    assert isinstance(ticket, Ticket)
    assert ticket == EXPECTED


def test_with_result(fake_model):
    ticket, result = fake_model.decide("Stripe is down", Ticket, with_result=True)
    assert ticket == EXPECTED
    assert isinstance(result, Result)
    assert list(result.answers) == ["team", "priority", "urgent", "severity", "customer.tier"]
    assert result.answers["urgent"].noul == 0.75


def test_the_questions_asked():
    backend = Recording()
    DecisionModel(backend).decide({"text": "Stripe is down"}, Ticket)
    (request,) = backend.requests
    assert request.state == {"text": "Stripe is down"}
    team = request.questions["team"]
    assert team.instructions == "Triage the ticket.\n\nWhich team?"
    assert team.criteria == {"billing": None, "tech": None}
    assert request.questions["severity"].criteria == ["1", "2", "3"]
    assert request.questions["customer.tier"].instructions == "Triage the ticket.\n\nTier"


def test_images_go_along():
    backend = Recording(supports_images=True)
    png = "data:image/png;base64,iVBORw0KGgo="
    DecisionModel(backend).decide("see the screenshot", Ticket, images=[png])
    assert backend.requests[0].images == [png]


def test_a_field_it_cannot_answer_is_named(fake_model):
    class Note(BaseModel):
        urgent: bool
        customer: "Contact"

    class Contact(BaseModel):
        name: str

    Note.model_rebuild()
    with pytest.raises(DecisionError) as caught:
        fake_model.decide("x", Note)
    assert caught.value.param == "customer.name"
    assert caught.value.message.startswith("Note: free text is not answered")


def test_the_models_limits_name_the_field():
    model = DecisionModel(FakeBackend(max_score_levels=2))
    with pytest.raises(DecisionError) as caught:
        model.decide("x", Ticket)
    assert caught.value.param == "severity"
    assert "3 levels" in caught.value.message


def test_the_models_own_refusal_names_the_field():
    """A refusal only the model knows (here: instructions it requires, which a
    field without description or title lacks) names the field too."""

    class Bare(BaseModel):
        flag: bool = Field(title="")

    model = DecisionModel(FakeBackend(requires_instructions=True))
    with pytest.raises(DecisionError) as caught:
        model.decide("x", Bare)
    assert caught.value.param == "flag"
    assert caught.value.message == "Bare: instructions are required"


def test_other_refusals_pass_through():
    model = DecisionModel(FakeBackend())
    with pytest.raises(DecisionError) as caught:
        model.decide("x", Ticket, images=["data:image/png;base64,iVBORw0KGgo="])
    assert caught.value.param == "images"


def test_answers_the_class_refuses():
    class Picky(BaseModel):
        team: Literal["billing", "tech"]

        @field_validator("team")
        @classmethod
        def not_billing(cls, value):
            if value == "billing":
                raise ValueError("billing is closed")
            return value

    model = DecisionModel(FakeBackend())
    with pytest.raises(DecisionError) as caught:
        model.decide("x", Picky)
    assert caught.value.param == "team"
    assert "do not validate as Picky" in caught.value.message


def test_aliases(fake_model):
    class Aliased(BaseModel):
        urgent: bool = Field(alias="isUrgent")

    assert fake_model.decide("x", Aliased).urgent is True


def test_with_result_needs_a_class(fake_model):
    with pytest.raises(TypeError):
        fake_model.decide("x", {"q": {"type": "noul"}}, with_result=True)
