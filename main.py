import copy
import hashlib
import json
import os
import sqlite3
import threading
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


app = FastAPI(title="Content Addressed ML Pipeline")

DB_PATH = os.environ.get("PIPELINE_DB", "pipeline.db")
LOCK = threading.RLock()

NODES = [
    "verify_data",
    "prepare",
    "train",
    "evaluate",
    "register",
    "publish",
]

PARENT = {
    "verify_data": None,
    "prepare": "verify_data",
    "train": "prepare",
    "evaluate": "train",
    "register": "evaluate",
    "publish": "register",
}

REQUIRED_INPUTS = [
    "generation",
    "checksum",
    "canonicalData",
    "prepareCode",
    "prepareConfig",
    "trainCode",
    "trainConfig",
    "runtime",
    "evaluateCode",
    "evaluateConfig",
    "schemaDigest",
    "publishConfig",
]

STATUSES = {
    "started",
    "succeeded",
    "retryable_failed",
    "terminal_failed",
}

EVENT_FIELDS = {
    "eventId",
    "revision",
    "node",
    "attempt",
    "status",
    "key",
    "artifactDigest",
    "receiptId",
}

MAX_SAFE_INTEGER = 9007199254740991


# ============================================================
# JSON helpers
# ============================================================

def compact_json(value: Any) -> str:
    """
    Compact canonical JSON.

    Arrays retain their exact order.
    Object keys are sorted so that semantically identical
    metadata has one canonical representation.
    """
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def sha256_json_array(values):
    """
    SHA-256 over UTF-8 compact JSON array.
    """
    text = compact_json(values)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ============================================================
# Validation
# ============================================================

def safe_positive_integer(value):
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 1
        and value <= MAX_SAFE_INTEGER
    )


def non_empty_string(value):
    return isinstance(value, str) and len(value) > 0


def conflict(code):
    return JSONResponse(
        status_code=409,
        content={"error": code},
    )


def valid_request(body):
    if not isinstance(body, dict):
        return False

    if not non_empty_string(body.get("session")):
        return False

    if not safe_positive_integer(body.get("revision")):
        return False

    if not isinstance(body.get("inputs"), dict):
        return False

    inputs = body["inputs"]

    for name in REQUIRED_INPUTS:
        if not non_empty_string(inputs.get(name)):
            return False

    if not isinstance(body.get("events"), list):
        return False

    return True


def valid_event(event):
    if not isinstance(event, dict):
        return False

    # Exactly eight fields.
    if set(event.keys()) != EVENT_FIELDS:
        return False

    if not non_empty_string(event["eventId"]):
        return False

    if not safe_positive_integer(event["revision"]):
        return False

    if event["node"] not in NODES:
        return False

    if not safe_positive_integer(event["attempt"]):
        return False

    if event["status"] not in STATUSES:
        return False

    if not non_empty_string(event["key"]):
        return False

    if event["status"] == "succeeded":
        if not non_empty_string(event["artifactDigest"]):
            return False
    else:
        if event["artifactDigest"] is not None:
            return False

    # Only successful register/publish events have receipts.
    if event["node"] in ("register", "publish"):
        if event["status"] == "succeeded":
            expected = f"receipt:{event['node']}:{event['key']}"
            if event["receiptId"] != expected:
                return False
        else:
            if event["receiptId"] is not None:
                return False
    else:
        if event["receiptId"] is not None:
            return False

    return True


# ============================================================
# Persistent SQLite state
# ============================================================

def connection():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            session TEXT PRIMARY KEY,
            state TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def load_session(session):
    conn = connection()
    try:
        row = conn.execute(
            "SELECT state FROM sessions WHERE session = ?",
            (session,),
        ).fetchone()

        if row is None:
            return None

        return json.loads(row[0])
    finally:
        conn.close()


def save_session(session, state):
    conn = connection()

    try:
        encoded = compact_json(state)

        conn.execute(
            """
            INSERT INTO sessions(session, state)
            VALUES (?, ?)
            ON CONFLICT(session)
            DO UPDATE SET state = excluded.state
            """,
            (session, encoded),
        )

        conn.commit()
    finally:
        conn.close()


# ============================================================
# State creation
# ============================================================

def new_state(revision, inputs):
    return {
        "revision": revision,
        "inputs": copy.deepcopy(inputs),

        # eventId -> canonical event JSON
        "events": {},

        # Current revision state.
        #
        # node -> {
        #   status,
        #   attempt,
        #   eventId,
        #   artifactDigest
        # }
        "nodeStates": {},

        # Immutable successful cache.
        #
        # node -> key -> {
        #   artifactDigest,
        #   eventId
        # }
        "cache": {
            node: {}
            for node in NODES
        },
    }


# ============================================================
# Cache helpers
# ============================================================

def cache_entry(state, node, key):
    if key is None:
        return None

    return state["cache"][node].get(key)


def cached_artifact(state, node, key):
    entry = cache_entry(state, node, key)

    if entry is None:
        return None

    return entry["artifactDigest"]


# ============================================================
# Dependency/key calculation
# ============================================================

def calculate_dependencies(state):
    """
    IMPORTANT:

    Keys are calculated from left to right.

    A node's key is NULL unless its parent has a reusable
    successful artifact.

    The actual cache key formula follows the assignment exactly.
    """

    inputs = state["inputs"]
    result = {}

    # --------------------------------------------------------
    # verify_data
    #
    # [generation, checksum]
    # --------------------------------------------------------

    verify_key = sha256_json_array([
        inputs["generation"],
        inputs["checksum"],
    ])

    result["verify_data"] = {
        "key": verify_key,
        "ready": True,
        "deps": {
            "generation": inputs["generation"],
            "checksum": inputs["checksum"],
            "cacheKey": verify_key,
        },
    }

    verify_artifact = cached_artifact(
        state,
        "verify_data",
        verify_key,
    )

    # --------------------------------------------------------
    # prepare
    #
    # [canonicalData, prepareCode, prepareConfig]
    #
    # The key itself does not include verify_data's artifact,
    # BUT it is not available until verify_data is reusable.
    # --------------------------------------------------------

    if verify_artifact is None:
        result["prepare"] = {
            "key": None,
            "ready": False,
            "deps": {
                "canonicalData": inputs["canonicalData"],
                "prepareCode": inputs["prepareCode"],
                "prepareConfig": inputs["prepareConfig"],
                "cacheKey": None,
            },
        }
    else:
        prepare_key = sha256_json_array([
            inputs["canonicalData"],
            inputs["prepareCode"],
            inputs["prepareConfig"],
        ])

        result["prepare"] = {
            "key": prepare_key,
            "ready": True,
            "deps": {
                "canonicalData": inputs["canonicalData"],
                "prepareCode": inputs["prepareCode"],
                "prepareConfig": inputs["prepareConfig"],
                "cacheKey": prepare_key,
            },
        }

    prepare_artifact = cached_artifact(
        state,
        "prepare",
        result["prepare"]["key"],
    )

    # --------------------------------------------------------
    # train
    #
    # [prepareArtifact, trainCode, trainConfig, runtime]
    # --------------------------------------------------------

    if prepare_artifact is None:
        result["train"] = {
            "key": None,
            "ready": False,
            "deps": {
                "prepareArtifact": None,
                "trainCode": inputs["trainCode"],
                "trainConfig": inputs["trainConfig"],
                "runtime": inputs["runtime"],
                "cacheKey": None,
            },
        }
    else:
        train_key = sha256_json_array([
            prepare_artifact,
            inputs["trainCode"],
            inputs["trainConfig"],
            inputs["runtime"],
        ])

        result["train"] = {
            "key": train_key,
            "ready": True,
            "deps": {
                "prepareArtifact": prepare_artifact,
                "trainCode": inputs["trainCode"],
                "trainConfig": inputs["trainConfig"],
                "runtime": inputs["runtime"],
                "cacheKey": train_key,
            },
        }

    train_artifact = cached_artifact(
        state,
        "train",
        result["train"]["key"],
    )

    # --------------------------------------------------------
    # evaluate
    #
    # [trainArtifact, canonicalData, evaluateCode, evaluateConfig]
    # --------------------------------------------------------

    if train_artifact is None:
        result["evaluate"] = {
            "key": None,
            "ready": False,
            "deps": {
                "trainArtifact": None,
                "canonicalData": inputs["canonicalData"],
                "evaluateCode": inputs["evaluateCode"],
                "evaluateConfig": inputs["evaluateConfig"],
                "cacheKey": None,
            },
        }
    else:
        evaluate_key = sha256_json_array([
            train_artifact,
            inputs["canonicalData"],
            inputs["evaluateCode"],
            inputs["evaluateConfig"],
        ])

        result["evaluate"] = {
            "key": evaluate_key,
            "ready": True,
            "deps": {
                "trainArtifact": train_artifact,
                "canonicalData": inputs["canonicalData"],
                "evaluateCode": inputs["evaluateCode"],
                "evaluateConfig": inputs["evaluateConfig"],
                "cacheKey": evaluate_key,
            },
        }

    evaluate_artifact = cached_artifact(
        state,
        "evaluate",
        result["evaluate"]["key"],
    )

    # --------------------------------------------------------
    # register
    #
    # [evaluateArtifact, schemaDigest]
    # --------------------------------------------------------

    if evaluate_artifact is None:
        result["register"] = {
            "key": None,
            "ready": False,
            "deps": {
                "evaluateArtifact": None,
                "schemaDigest": inputs["schemaDigest"],
                "cacheKey": None,
            },
        }
    else:
        register_key = sha256_json_array([
            evaluate_artifact,
            inputs["schemaDigest"],
        ])

        result["register"] = {
            "key": register_key,
            "ready": True,
            "deps": {
                "evaluateArtifact": evaluate_artifact,
                "schemaDigest": inputs["schemaDigest"],
                "cacheKey": register_key,
            },
        }

    register_artifact = cached_artifact(
        state,
        "register",
        result["register"]["key"],
    )

    # --------------------------------------------------------
    # publish
    #
    # [registerArtifact, publishConfig]
    # --------------------------------------------------------

    if register_artifact is None:
        result["publish"] = {
            "key": None,
            "ready": False,
            "deps": {
                "registerArtifact": None,
                "publishConfig": inputs["publishConfig"],
                "cacheKey": None,
            },
        }
    else:
        publish_key = sha256_json_array([
            register_artifact,
            inputs["publishConfig"],
        ])

        result["publish"] = {
            "key": publish_key,
            "ready": True,
            "deps": {
                "registerArtifact": register_artifact,
                "publishConfig": inputs["publishConfig"],
                "cacheKey": publish_key,
            },
        }

    return result


# ============================================================
# Event processing
# ============================================================

def process_event(state, event):
    """
    Returns:
        accepted
        ignored

    Raises:
        ValueError(error code)
    """

    # --------------------------------------------------------
    # Older revision events are stale and ignored.
    # --------------------------------------------------------

    if event["revision"] != state["revision"]:
        return "ignored"

    node = event["node"]

    # --------------------------------------------------------
    # Event ID is global within a session.
    # --------------------------------------------------------

    canonical = compact_json(event)

    if event["eventId"] in state["events"]:
        old = state["events"][event["eventId"]]

        if old == canonical:
            # Exact replay.
            return "ignored"

        raise ValueError("EVENT_ID_CONFLICT")

    # --------------------------------------------------------
    # Calculate the CURRENT key.
    # --------------------------------------------------------

    deps = calculate_dependencies(state)
    current_key = deps[node]["key"]

    # Wrong/unavailable key is ignored.
    if current_key is None:
        return "ignored"

    if event["key"] != current_key:
        return "ignored"

    # --------------------------------------------------------
    # Parent-gated processing.
    # --------------------------------------------------------

    if not deps[node]["ready"]:
        return "ignored"

    # --------------------------------------------------------
    # Existing successful cache is immutable.
    # --------------------------------------------------------

    cached = cache_entry(
        state,
        node,
        current_key,
    )

    if cached is not None:

        if event["status"] == "succeeded":
            if event["artifactDigest"] != cached["artifactDigest"]:
                raise ValueError("EVIDENCE_CONFLICT")

        raise ValueError("STATUS_CONFLICT")

    # --------------------------------------------------------
    # Current attempt state.
    # --------------------------------------------------------

    previous = state["nodeStates"].get(node)

    # No current state.
    if previous is None:

        # Only started(1) can begin a node.
        if (
            event["status"] == "started"
            and event["attempt"] == 1
        ):
            state["nodeStates"][node] = {
                "status": "started",
                "attempt": 1,
                "eventId": event["eventId"],
                "artifactDigest": None,
            }

            state["events"][event["eventId"]] = canonical

            return "accepted"

        # A success/failure without the initial start is ignored.
        return "ignored"

    previous_status = previous["status"]
    previous_attempt = previous["attempt"]
    attempt = event["attempt"]
    status = event["status"]

    # Lower attempt is stale.
    if attempt < previous_attempt:
        return "ignored"

    # --------------------------------------------------------
    # started(n)
    # --------------------------------------------------------

    if previous_status == "started":

        # Completion must finish the SAME attempt.
        if attempt != previous_attempt:
            raise ValueError("STATUS_CONFLICT")

        if status == "succeeded":
            artifact = event["artifactDigest"]

            # First successful artifact permanently owns key.
            state["cache"][node][current_key] = {
                "artifactDigest": artifact,
                "eventId": event["eventId"],
            }

            state["nodeStates"][node] = {
                "status": "succeeded",
                "attempt": attempt,
                "eventId": event["eventId"],
                "artifactDigest": artifact,
            }

            state["events"][event["eventId"]] = canonical
            return "accepted"

        if status == "retryable_failed":
            state["nodeStates"][node] = {
                "status": "retryable_failed",
                "attempt": attempt,
                "eventId": event["eventId"],
                "artifactDigest": None,
            }

            state["events"][event["eventId"]] = canonical
            return "accepted"

        if status == "terminal_failed":
            state["nodeStates"][node] = {
                "status": "terminal_failed",
                "attempt": attempt,
                "eventId": event["eventId"],
                "artifactDigest": None,
            }

            state["events"][event["eventId"]] = canonical
            return "accepted"

        raise ValueError("STATUS_CONFLICT")

    # --------------------------------------------------------
    # retryable_failed(n)
    # --------------------------------------------------------

    if previous_status == "retryable_failed":

        if (
            status == "started"
            and attempt == previous_attempt + 1
        ):
            state["nodeStates"][node] = {
                "status": "started",
                "attempt": attempt,
                "eventId": event["eventId"],
                "artifactDigest": None,
            }

            state["events"][event["eventId"]] = canonical
            return "accepted"

        raise ValueError("STATUS_CONFLICT")

    # --------------------------------------------------------
    # terminal_failed
    # --------------------------------------------------------

    if previous_status == "terminal_failed":
        raise ValueError("STATUS_CONFLICT")

    # --------------------------------------------------------
    # succeeded without cache should never normally occur,
    # because successful events are immediately cached.
    # --------------------------------------------------------

    if previous_status == "succeeded":
        raise ValueError("STATUS_CONFLICT")

    raise ValueError("STATUS_CONFLICT")


# ============================================================
# Response generation
# ============================================================

def node_response(state, node, deps):
    key = deps[node]["key"]
    previous = state["nodeStates"].get(node)

    # --------------------------------------------------------
    # Successful cache always wins.
    # --------------------------------------------------------

    cached = cache_entry(
        state,
        node,
        key,
    )

    if cached is not None:
        return {
            "node": node,
            "action": "reuse",
            "reasonCodes": ["CACHE_HIT"],
            "dependencyDigests": deps[node]["deps"],
            "triggeringEventIds": [
                cached["eventId"]
            ],
        }

    # --------------------------------------------------------
    # Current running state.
    # --------------------------------------------------------

    if previous is not None:

        if previous["status"] == "started":
            return {
                "node": node,
                "action": "block",
                "reasonCodes": ["RUNNING"],
                "dependencyDigests": deps[node]["deps"],
                "triggeringEventIds": [
                    previous["eventId"]
                ],
            }

        if previous["status"] == "retryable_failed":
            return {
                "node": node,
                "action": "rerun",
                "reasonCodes": ["RETRYABLE_FAILURE"],
                "dependencyDigests": deps[node]["deps"],
                "triggeringEventIds": [
                    previous["eventId"]
                ],
            }

        if previous["status"] == "terminal_failed":
            return {
                "node": node,
                "action": "block",
                "reasonCodes": ["TERMINAL_FAILURE"],
                "dependencyDigests": deps[node]["deps"],
                "triggeringEventIds": [
                    previous["eventId"]
                ],
            }

    # --------------------------------------------------------
    # Parent gating.
    # --------------------------------------------------------

    parent = PARENT[node]

    if parent is not None:

        parent_response = node_response(
            state,
            parent,
            deps,
        )

        parent_reason = parent_response["reasonCodes"][0]

        if parent_reason in (
            "TERMINAL_FAILURE",
            "UPSTREAM_TERMINAL",
        ):
            reason = "UPSTREAM_TERMINAL"
        else:
            reason = "UPSTREAM_PENDING"

        return {
            "node": node,
            "action": "block",
            "reasonCodes": [reason],
            "dependencyDigests": deps[node]["deps"],
            "triggeringEventIds": parent_response[
                "triggeringEventIds"
            ],
        }

    # --------------------------------------------------------
    # Ready, no cache.
    # --------------------------------------------------------

    return {
        "node": node,
        "action": "rerun",
        "reasonCodes": ["CACHE_MISS"],
        "dependencyDigests": deps[node]["deps"],
        "triggeringEventIds": [],
    }


def make_response(state, accepted, ignored):
    deps = calculate_dependencies(state)

    return {
        "revision": state["revision"],
        "acceptedEventIds": accepted,
        "ignoredEventIds": ignored,
        "nodes": [
            node_response(state, node, deps)
            for node in NODES
        ],
    }


# ============================================================
# HTTP
# ============================================================

@app.get("/")
async def root():
    return {
        "service": "content-addressed-ml-pipeline",
        "status": "ok",
    }


@app.post("/pipeline")
async def pipeline(request: Request):

    # --------------------------------------------------------
    # JSON parsing
    # --------------------------------------------------------

    try:
        content_type = request.headers.get(
            "content-type",
            "",
        )

        if "application/json" not in content_type:
            return conflict("INVALID_REQUEST")

        raw = await request.body()

        body = json.loads(
            raw.decode("utf-8")
        )

    except Exception:
        return conflict("INVALID_REQUEST")

    if not valid_request(body):
        return conflict("INVALID_REQUEST")

    session = body["session"]
    revision = body["revision"]
    inputs = body["inputs"]
    events = body["events"]

    # --------------------------------------------------------
    # Lock makes the complete batch atomic.
    # --------------------------------------------------------

    with LOCK:

        old = load_session(session)

        # ----------------------------------------------------
        # First request for session.
        # ----------------------------------------------------

        if old is None:

            state = new_state(
                revision,
                inputs,
            )

        # ----------------------------------------------------
        # Same revision.
        # ----------------------------------------------------

        elif revision == old["revision"]:

            if compact_json(inputs) != compact_json(
                old["inputs"]
            ):
                return conflict(
                    "REVISION_CONFLICT"
                )

            state = copy.deepcopy(old)

        # ----------------------------------------------------
        # New revision.
        #
        # Current attempts and terminal states disappear.
        # Successful cache survives.
        # ----------------------------------------------------

        elif revision > old["revision"]:

            state = new_state(
                revision,
                inputs,
            )

            state["cache"] = copy.deepcopy(
                old["cache"]
            )

        # ----------------------------------------------------
        # Older revision request.
        #
        # The current revision remains authoritative.
        # ----------------------------------------------------

        else:

            state = copy.deepcopy(old)

        accepted = []
        ignored = []

        # ----------------------------------------------------
        # Process events in EXACT input order.
        #
        # Nothing is written to SQLite until ALL events pass.
        # ----------------------------------------------------

        try:

            for event in events:

                if not valid_event(event):
                    return conflict(
                        "INVALID_EVENT"
                    )

                result = process_event(
                    state,
                    event,
                )

                if result == "accepted":
                    accepted.append(
                        event["eventId"]
                    )
                else:
                    ignored.append(
                        event["eventId"]
                    )

        except ValueError as exc:

            # IMPORTANT:
            # We have NOT saved `state`, so the complete batch
            # automatically rolls back.
            return conflict(str(exc))

        # ----------------------------------------------------
        # Persist only after entire batch succeeds.
        # ----------------------------------------------------

        save_session(
            session,
            state,
        )

        return make_response(
            state,
            accepted,
            ignored,
        )
