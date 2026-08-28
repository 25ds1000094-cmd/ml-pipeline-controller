import copy
import hashlib
import json
import os
import sqlite3
import threading
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


app = FastAPI(title="Content-Addressed ML Pipeline")


# ============================================================
# Configuration
# ============================================================

DB_PATH = os.environ.get("PIPELINE_DB", "pipeline.db")

NODES = [
    "verify_data",
    "prepare",
    "train",
    "evaluate",
    "register",
    "publish",
]

PARENTS = {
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

STATUSES = {
    "started",
    "succeeded",
    "retryable_failed",
    "terminal_failed",
}

ERROR_CODES = {
    "INVALID_REQUEST",
    "INVALID_EVENT",
    "EVENT_ID_CONFLICT",
    "REVISION_CONFLICT",
    "EVIDENCE_CONFLICT",
    "STATUS_CONFLICT",
}

MAX_SAFE_INTEGER = 9007199254740991

# One worker is used on Render, but this lock also makes batches
# atomic if multiple requests arrive at the same time.
STATE_LOCK = threading.RLock()


# ============================================================
# SQLite persistence
# ============================================================

def db_connection():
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


def load_session(session: str):
    conn = db_connection()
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


def save_session(session: str, state: dict):
    conn = db_connection()
    try:
        encoded = json.dumps(
            state,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )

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
# JSON / hashing helpers
# ============================================================

def compact_json(value: Any) -> str:
    """
    Deterministic compact JSON.

    sort_keys=True makes object comparisons deterministic.
    Arrays keep their exact order.
    """
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def content_key(values: list[str]) -> str:
    """
    SHA-256 over a compact JSON array.
    """
    return sha256_text(compact_json(values))


# ============================================================
# Validation helpers
# ============================================================

def is_safe_positive_integer(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 1 <= value <= MAX_SAFE_INTEGER
    )


def is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and len(value) > 0


def error_response(code: str):
    return JSONResponse(
        status_code=409,
        content={"error": code},
    )


def validate_request_body(body: Any):
    if not isinstance(body, dict):
        return False

    if not is_non_empty_string(body.get("session")):
        return False

    if not is_safe_positive_integer(body.get("revision")):
        return False

    inputs = body.get("inputs")

    if not isinstance(inputs, dict):
        return False

    for name in REQUIRED_INPUTS:
        if not is_non_empty_string(inputs.get(name)):
            return False

    if not isinstance(body.get("events"), list):
        return False

    return True


def validate_event_shape(event: Any) -> bool:
    if not isinstance(event, dict):
        return False

    # Event must contain exactly the eight listed fields.
    if set(event.keys()) != EVENT_FIELDS:
        return False

    if not is_non_empty_string(event["eventId"]):
        return False

    if not is_safe_positive_integer(event["revision"]):
        return False

    if not is_non_empty_string(event["node"]):
        return False

    if not is_safe_positive_integer(event["attempt"]):
        return False

    if event["status"] not in STATUSES:
        return False

    if not is_non_empty_string(event["key"]):
        return False

    artifact = event["artifactDigest"]
    receipt = event["receiptId"]

    if event["status"] == "succeeded":
        if not is_non_empty_string(artifact):
            return False
    else:
        if artifact is not None:
            return False

    # Register/publish successful events require a receipt.
    if (
        event["status"] == "succeeded"
        and event["node"] in {"register", "publish"}
    ):
        expected = f"receipt:{event['node']}:{event['key']}"
        if receipt != expected:
            return False
    else:
        if receipt is not None:
            return False

    return True


# ============================================================
# State helpers
# ============================================================

def empty_state(revision: int, inputs: dict) -> dict:
    return {
        "revision": revision,
        "inputs": copy.deepcopy(inputs),

        # eventId -> canonical JSON representation
        "events": {},

        # Current revision's node state.
        #
        # Examples:
        # {
        #   "status": "started",
        #   "attempt": 1,
        #   "eventId": "e1",
        #   "artifactDigest": None
        # }
        "nodes": {},

        # Successful content-addressed cache.
        #
        # cache[node][key] = {
        #     artifactDigest: "...",
        #     eventId: "..."
        # }
        "cache": {
            node: {}
            for node in NODES
        },
    }


def node_state(state: dict, node: str):
    return state["nodes"].get(node)


def cached_result(state: dict, node: str, key: str | None):
    if key is None:
        return None

    return state["cache"][node].get(key)


# ============================================================
# Dependency / key calculation
# ============================================================

def calculate_pipeline_information(state: dict):
    """
    Walk from left to right.

    Returns:
        info[node] = {
            "ready": bool,
            "key": str | None,
            "dependencyDigests": dict,
            "artifact": str | None
        }
    """

    inputs = state["inputs"]

    info = {}

    # --------------------------------------------------------
    # verify_data
    # --------------------------------------------------------

    verify_key = content_key([
        inputs["generation"],
        inputs["checksum"],
    ])

    info["verify_data"] = {
        "ready": True,
        "key": verify_key,
        "dependencyDigests": {
            "generation": inputs["generation"],
            "checksum": inputs["checksum"],
            "cacheKey": verify_key,
        },
        "artifact": None,
    }

    # --------------------------------------------------------
    # prepare
    # --------------------------------------------------------

    verify_artifact = reusable_artifact(
        state,
        "verify_data",
        info["verify_data"]["key"],
    )

    if verify_artifact is None:
        info["prepare"] = {
            "ready": False,
            "key": None,
            "dependencyDigests": {
                "canonicalData": inputs["canonicalData"],
                "prepareCode": inputs["prepareCode"],
                "prepareConfig": inputs["prepareConfig"],
                "cacheKey": None,
            },
            "artifact": None,
        }
    else:
        prepare_key = content_key([
            inputs["canonicalData"],
            inputs["prepareCode"],
            inputs["prepareConfig"],
        ])

        info["prepare"] = {
            "ready": True,
            "key": prepare_key,
            "dependencyDigests": {
                "canonicalData": inputs["canonicalData"],
                "prepareCode": inputs["prepareCode"],
                "prepareConfig": inputs["prepareConfig"],
                "cacheKey": prepare_key,
            },
            "artifact": None,
        }

    # --------------------------------------------------------
    # train
    # --------------------------------------------------------

    prepare_artifact = reusable_artifact(
        state,
        "prepare",
        info["prepare"]["key"],
    )

    if prepare_artifact is None:
        info["train"] = {
            "ready": False,
            "key": None,
            "dependencyDigests": {
                "prepareArtifact": None,
                "trainCode": inputs["trainCode"],
                "trainConfig": inputs["trainConfig"],
                "runtime": inputs["runtime"],
                "cacheKey": None,
            },
            "artifact": None,
        }
    else:
        train_key = content_key([
            prepare_artifact,
            inputs["trainCode"],
            inputs["trainConfig"],
            inputs["runtime"],
        ])

        info["train"] = {
            "ready": True,
            "key": train_key,
            "dependencyDigests": {
                "prepareArtifact": prepare_artifact,
                "trainCode": inputs["trainCode"],
                "trainConfig": inputs["trainConfig"],
                "runtime": inputs["runtime"],
                "cacheKey": train_key,
            },
            "artifact": None,
        }

    # --------------------------------------------------------
    # evaluate
    # --------------------------------------------------------

    train_artifact = reusable_artifact(
        state,
        "train",
        info["train"]["key"],
    )

    if train_artifact is None:
        info["evaluate"] = {
            "ready": False,
            "key": None,
            "dependencyDigests": {
                "trainArtifact": None,
                "canonicalData": inputs["canonicalData"],
                "evaluateCode": inputs["evaluateCode"],
                "evaluateConfig": inputs["evaluateConfig"],
                "cacheKey": None,
            },
            "artifact": None,
        }
    else:
        evaluate_key = content_key([
            train_artifact,
            inputs["canonicalData"],
            inputs["evaluateCode"],
            inputs["evaluateConfig"],
        ])

        info["evaluate"] = {
            "ready": True,
            "key": evaluate_key,
            "dependencyDigests": {
                "trainArtifact": train_artifact,
                "canonicalData": inputs["canonicalData"],
                "evaluateCode": inputs["evaluateCode"],
                "evaluateConfig": inputs["evaluateConfig"],
                "cacheKey": evaluate_key,
            },
            "artifact": None,
        }

    # --------------------------------------------------------
    # register
    # --------------------------------------------------------

    evaluate_artifact = reusable_artifact(
        state,
        "evaluate",
        info["evaluate"]["key"],
    )

    if evaluate_artifact is None:
        info["register"] = {
            "ready": False,
            "key": None,
            "dependencyDigests": {
                "evaluateArtifact": None,
                "schemaDigest": inputs["schemaDigest"],
                "cacheKey": None,
            },
            "artifact": None,
        }
    else:
        register_key = content_key([
            evaluate_artifact,
            inputs["schemaDigest"],
        ])

        info["register"] = {
            "ready": True,
            "key": register_key,
            "dependencyDigests": {
                "evaluateArtifact": evaluate_artifact,
                "schemaDigest": inputs["schemaDigest"],
                "cacheKey": register_key,
            },
            "artifact": None,
        }

    # --------------------------------------------------------
    # publish
    # --------------------------------------------------------

    register_artifact = reusable_artifact(
        state,
        "register",
        info["register"]["key"],
    )

    if register_artifact is None:
        info["publish"] = {
            "ready": False,
            "key": None,
            "dependencyDigests": {
                "registerArtifact": None,
                "publishConfig": inputs["publishConfig"],
                "cacheKey": None,
            },
            "artifact": None,
        }
    else:
        publish_key = content_key([
            register_artifact,
            inputs["publishConfig"],
        ])

        info["publish"] = {
            "ready": True,
            "key": publish_key,
            "dependencyDigests": {
                "registerArtifact": register_artifact,
                "publishConfig": inputs["publishConfig"],
                "cacheKey": publish_key,
            },
            "artifact": None,
        }

    return info


def reusable_artifact(state: dict, node: str, key: str | None):
    """
    A node is reusable if its current key has a successful cache entry.
    """
    if key is None:
        return None

    cached = cached_result(state, node, key)

    if cached is None:
        return None

    return cached["artifactDigest"]


# ============================================================
# Event processing
# ============================================================

def process_event(state: dict, event: dict):
    """
    Returns:
        "accepted"
        "ignored"
        or raises ValueError(error_code)
    """

    # --------------------------------------------------------
    # Wrong revision = stale event.
    # --------------------------------------------------------

    if event["revision"] != state["revision"]:
        return "ignored"

    node = event["node"]

    # Wrong node is ignored.
    if node not in NODES:
        return "ignored"

    # Calculate current keys before processing.
    info = calculate_pipeline_information(state)
    current_key = info[node]["key"]

    # Wrong key is ignored.
    if current_key is None or event["key"] != current_key:
        return "ignored"

    # Parent must be reusable.
    if not info[node]["ready"]:
        return "ignored"

    # --------------------------------------------------------
    # Event ID handling
    # --------------------------------------------------------

    canonical_event = compact_json(event)

    previous_event = state["events"].get(event["eventId"])

    if previous_event is not None:
        if previous_event == canonical_event:
            # Exact replay.
            return "ignored"

        raise ValueError("EVENT_ID_CONFLICT")

    # --------------------------------------------------------
    # Successful cache already exists.
    # --------------------------------------------------------

    cached = cached_result(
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
    # Current state
    # --------------------------------------------------------

    previous = node_state(state, node)

    status = event["status"]
    attempt = event["attempt"]

    # --------------------------------------------------------
    # No previous state
    # --------------------------------------------------------

    if previous is None:
        if status == "started" and attempt == 1:
            state["nodes"][node] = {
                "status": "started",
                "attempt": 1,
                "eventId": event["eventId"],
                "artifactDigest": None,
            }

            state["events"][event["eventId"]] = canonical_event
            return "accepted"

        # Completion or attempt > 1 without start is ignored.
        return "ignored"

    previous_status = previous["status"]
    previous_attempt = previous["attempt"]

    # --------------------------------------------------------
    # Lower attempt = ignored
    # --------------------------------------------------------

    if attempt < previous_attempt:
        return "ignored"

    # --------------------------------------------------------
    # started(n)
    # --------------------------------------------------------

    if previous_status == "started":
        if status in {"succeeded", "retryable_failed", "terminal_failed"}:
            if attempt != previous_attempt:
                raise ValueError("STATUS_CONFLICT")

            if status == "succeeded":
                artifact = event["artifactDigest"]

                # Permanently bind this key to its first artifact.
                state["cache"][node][current_key] = {
                    "artifactDigest": artifact,
                    "eventId": event["eventId"],
                }

                state["nodes"][node] = {
                    "status": "succeeded",
                    "attempt": attempt,
                    "eventId": event["eventId"],
                    "artifactDigest": artifact,
                }

            elif status == "retryable_failed":
                state["nodes"][node] = {
                    "status": "retryable_failed",
                    "attempt": attempt,
                    "eventId": event["eventId"],
                    "artifactDigest": None,
                }

            else:
                state["nodes"][node] = {
                    "status": "terminal_failed",
                    "attempt": attempt,
                    "eventId": event["eventId"],
                    "artifactDigest": None,
                }

            state["events"][event["eventId"]] = canonical_event
            return "accepted"

        raise ValueError("STATUS_CONFLICT")

    # --------------------------------------------------------
    # retryable_failed(n)
    # --------------------------------------------------------

    if previous_status == "retryable_failed":
        if status == "started" and attempt == previous_attempt + 1:
            state["nodes"][node] = {
                "status": "started",
                "attempt": attempt,
                "eventId": event["eventId"],
                "artifactDigest": None,
            }

            state["events"][event["eventId"]] = canonical_event
            return "accepted"

        raise ValueError("STATUS_CONFLICT")

    # --------------------------------------------------------
    # terminal_failed
    # --------------------------------------------------------

    if previous_status == "terminal_failed":
        raise ValueError("STATUS_CONFLICT")

    # --------------------------------------------------------
    # succeeded
    # --------------------------------------------------------

    if previous_status == "succeeded":
        raise ValueError("STATUS_CONFLICT")

    raise ValueError("STATUS_CONFLICT")


# ============================================================
# Response generation
# ============================================================

def determine_node_response(state: dict, node: str, info: dict):
    key = info[node]["key"]

    previous = node_state(state, node)

    # --------------------------------------------------------
    # Cached success
    # --------------------------------------------------------

    if key is not None:
        cached = cached_result(state, node, key)

        if cached is not None:
            return {
                "node": node,
                "action": "reuse",
                "reasonCodes": ["CACHE_HIT"],
                "dependencyDigests": info[node]["dependencyDigests"],
                "triggeringEventIds": [cached["eventId"]],
            }

    # --------------------------------------------------------
    # Current state
    # --------------------------------------------------------

    if previous is not None:
        if previous["status"] == "started":
            return {
                "node": node,
                "action": "block",
                "reasonCodes": ["RUNNING"],
                "dependencyDigests": info[node]["dependencyDigests"],
                "triggeringEventIds": [previous["eventId"]],
            }

        if previous["status"] == "terminal_failed":
            return {
                "node": node,
                "action": "block",
                "reasonCodes": ["TERMINAL_FAILURE"],
                "dependencyDigests": info[node]["dependencyDigests"],
                "triggeringEventIds": [previous["eventId"]],
            }

        if previous["status"] == "retryable_failed":
            return {
                "node": node,
                "action": "rerun",
                "reasonCodes": ["RETRYABLE_FAILURE"],
                "dependencyDigests": info[node]["dependencyDigests"],
                "triggeringEventIds": [previous["eventId"]],
            }

    # --------------------------------------------------------
    # Dependency isn't ready.
    # --------------------------------------------------------

    parent = PARENTS[node]

    if parent is not None:
        parent_response = determine_node_response(
            state,
            parent,
            info,
        )

        if parent_response["reasonCodes"] == ["TERMINAL_FAILURE"]:
            reason = "UPSTREAM_TERMINAL"
        else:
            reason = "UPSTREAM_PENDING"

        return {
            "node": node,
            "action": "block",
            "reasonCodes": [reason],
            "dependencyDigests": info[node]["dependencyDigests"],
            "triggeringEventIds": parent_response["triggeringEventIds"],
        }

    # --------------------------------------------------------
    # Ready without cache.
    # --------------------------------------------------------

    return {
        "node": node,
        "action": "rerun",
        "reasonCodes": ["CACHE_MISS"],
        "dependencyDigests": info[node]["dependencyDigests"],
        "triggeringEventIds": [],
    }


def make_response(state: dict, accepted_ids, ignored_ids):
    info = calculate_pipeline_information(state)

    nodes = []

    for node in NODES:
        nodes.append(
            determine_node_response(
                state,
                node,
                info,
            )
        )

    return {
        "revision": state["revision"],
        "acceptedEventIds": accepted_ids,
        "ignoredEventIds": ignored_ids,
        "nodes": nodes,
    }


# ============================================================
# HTTP endpoint
# ============================================================

@app.get("/")
async def root():
    return {
        "service": "content-addressed-ml-pipeline",
        "endpoint": "POST /pipeline",
        "status": "ok",
    }


@app.post("/pipeline")
async def pipeline(request: Request):
    # --------------------------------------------------------
    # Parse JSON manually so malformed requests can return
    # exactly the assignment's required 409 response.
    # --------------------------------------------------------

    try:
        content_type = request.headers.get("content-type", "")

        if "application/json" not in content_type:
            return error_response("INVALID_REQUEST")

        raw = await request.body()
        body = json.loads(raw.decode("utf-8"))

    except Exception:
        return error_response("INVALID_REQUEST")

    if not validate_request_body(body):
        return error_response("INVALID_REQUEST")

    session = body["session"]
    request_revision = body["revision"]
    inputs = body["inputs"]
    events = body["events"]

    # --------------------------------------------------------
    # Serialize access to a session and make the whole batch
    # atomic.
    # --------------------------------------------------------

    with STATE_LOCK:
        existing = load_session(session)

        # ----------------------------------------------------
        # First request for this session.
        # ----------------------------------------------------

        if existing is None:
            state = empty_state(
                request_revision,
                inputs,
            )

        else:
            current_revision = existing["revision"]

            # Same revision: inputs must be identical.
            if request_revision == current_revision:
                if compact_json(inputs) != compact_json(
                    existing["inputs"]
                ):
                    return error_response(
                        "REVISION_CONFLICT"
                    )

                state = copy.deepcopy(existing)

            # Newer revision replaces current pipeline state,
            # but successful cache entries survive.
            elif request_revision > current_revision:
                state = empty_state(
                    request_revision,
                    inputs,
                )

                state["cache"] = copy.deepcopy(
                    existing["cache"]
                )

            # Older request is stale. Keep the current state.
            else:
                state = copy.deepcopy(existing)

        accepted_ids = []
        ignored_ids = []

        # ----------------------------------------------------
        # Validate and process events in input order.
        #
        # We only save `state` after ALL events succeed.
        # Therefore a conflict rolls the entire batch back.
        # ----------------------------------------------------

        for event in events:

            if not validate_event_shape(event):
                return error_response("INVALID_EVENT")

            result = process_event(
                state,
                event,
            )

            if result == "accepted":
                accepted_ids.append(event["eventId"])

            else:
                ignored_ids.append(event["eventId"])

        # ----------------------------------------------------
        # Save only after the complete batch succeeds.
        # ----------------------------------------------------

        save_session(
            session,
            state,
        )

        return make_response(
            state,
            accepted_ids,
            ignored_ids,
        )
