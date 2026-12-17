"""Parse a Starlette Request into endpoint kwargs without mounting a route.

Stage-1 signatures stay plain Python (``ImageFile``, ``ChatCompletionRequest``).
``prepare`` runs APIPod stage-2 (Form/File rewrite + upload wrap). ``materialize``
binds the prepared callable with FastAPI ``get_dependant`` / ``solve_dependencies``
and returns the converted kwargs (media-toolkit objects, parsed models).
"""
from __future__ import annotations

import inspect
from collections.abc import Mapping
from contextlib import AsyncExitStack
from typing import Any, Callable

from fastapi.exceptions import RequestValidationError
from starlette.requests import Request

from apipod.engine.backend.fastapi.file_handling_mixin import _fast_api_file_handling_mixin
from apipod.engine.endpoint_config import EndpointExecutionPlan

from fastapi.dependencies.utils import get_dependant, solve_dependencies
try:
    from fastapi.dependencies.utils import get_flat_dependant
except ImportError:
    get_flat_dependant = None


# Starlette defaults max_part_size to 1 MiB; keep form parsing aligned with
# APIPod's upload budget so image/video multipart fields are not rejected early.
_DEFAULT_MAX_UPLOAD_MB = 1024.0


def _max_part_size_bytes(max_upload_file_size_mb: float | None) -> int:
    mb = max_upload_file_size_mb if max_upload_file_size_mb is not None else _DEFAULT_MAX_UPLOAD_MB
    return max(1, int(float(mb) * 1024 * 1024))


class RequestMaterializer(_fast_api_file_handling_mixin):
    """APIPod request materialization for both ``@endpoint`` and the generic gate."""

    def __init__(self, max_upload_file_size_mb: float | None = None) -> None:
        self.max_upload_file_size_mb = (
            max_upload_file_size_mb if max_upload_file_size_mb is not None else _DEFAULT_MAX_UPLOAD_MB
        )

    def prepare(
        self,
        func: Callable,
        max_upload_file_size_mb: float | None = None,
        plan: EndpointExecutionPlan | None = None,
    ) -> Callable:
        """Rewrite ``func`` the way a mounted APIPod route would (stage-2)."""
        prepared = self._prepare_func_for_media_file_upload_with_fastapi(
            func, max_upload_file_size_mb, plan=plan
        )
        # FastAPI follows ``__wrapped__`` and would see the pre-rewrite ImageFile
        # annotations. The mounted router already strips this on its wrappers.
        if hasattr(prepared, "__wrapped__"):
            del prepared.__wrapped__
        return prepared

    async def materialize(self, prepared: Callable, request: Request) -> dict[str, Any]:
        """Bind ``request`` to ``prepared`` and return converted keyword arguments.

        Calls the prepared wrapper so UploadFile / FileModel / URL values become
        media-toolkit objects. A collector that returns its kwargs is the usual
        ``prepared`` target.
        """
        values = await solve_request(
            prepared,
            request,
            max_part_size=_max_part_size_bytes(self.max_upload_file_size_mb),
        )
        result = prepared(**values)
        if inspect.isawaitable(result):
            result = await result
        if isinstance(result, dict):
            return result
        return values


async def solve_request(
    func: Callable,
    request: Request,
    *,
    max_part_size: int | None = None,
) -> dict[str, Any]:
    """Run FastAPI dependency solving for ``func`` against ``request``."""
    dependant = get_dependant(path=request.scope.get("path") or request.url.path, call=func)
    flat = get_flat_dependant(dependant) if get_flat_dependant is not None else dependant
    embed = _embed_body_fields(flat)
    part_size = max_part_size if max_part_size is not None else _max_part_size_bytes(_DEFAULT_MAX_UPLOAD_MB)
    body = await _read_body(request, flat, embed, max_part_size=part_size)
    body = _backfill_from_canonical_call(request, flat, embed, body)
    signature = inspect.signature(solve_dependencies).parameters
    async with AsyncExitStack() as stack:
        kwargs: dict[str, Any] = {"request": request, "dependant": dependant}
        if "body" in signature:
            kwargs["body"] = body
        if "async_exit_stack" in signature:
            kwargs["async_exit_stack"] = stack
        if "embed_body_fields" in signature:
            kwargs["embed_body_fields"] = embed
        solved = await solve_dependencies(**kwargs)
    return _solved_values(solved)


def _backfill_from_canonical_call(request: Request, flat: Any, embed: bool, body: Any) -> Any:
    """When invoked via canonical ``POST /{operation_key}``, backfill path params from query or body."""
    path_fields = getattr(flat, "path_params", None) or []
    if path_fields:
        scope_path = dict(request.scope.get("path_params") or {})
        changed = False
        for field in path_fields:
            key = getattr(field, "alias", None) or field.name
            if key in scope_path:
                continue
            if key in request.query_params:
                scope_path[key] = request.query_params[key]
                changed = True
            elif isinstance(body, Mapping) and key in body:
                scope_path[key] = body[key]
                changed = True
        if changed:
            request.scope["path_params"] = scope_path

    body_fields = getattr(flat, "body_params", None) or []
    if not embed and len(body_fields) == 1 and isinstance(body, dict):
        body_field = body_fields[0]
        bkey = getattr(body_field, "alias", None) or body_field.name
        model_fields = getattr(getattr(body_field, "type_", None), "model_fields", None)
        if bkey in body and isinstance(body[bkey], dict) and (not model_fields or bkey not in model_fields):
            body = body[bkey]
    return body


def _embed_body_fields(flat) -> bool:
    body_params = getattr(flat, "body_params", None) or []
    try:
        from fastapi.dependencies.utils import _should_embed_body_fields

        return _should_embed_body_fields(body_params)
    except Exception:
        return len(body_params) != 1


async def _read_body(
    request: Request,
    flat,
    embed: bool,
    *,
    max_part_size: int,
):
    """Read JSON or form body the way FastAPI's mounted route handler does."""
    from fastapi import params

    try:
        from fastapi.dependencies.utils import get_body_field
    except ImportError:
        get_body_field = None

    async def _form():
        return await request.form(max_part_size=max_part_size)

    body_field = (
        get_body_field(flat_dependant=flat, name="body", embed_body_fields=embed)
        if get_body_field is not None
        else None
    )
    if body_field is None:
        raw = await request.body()
        if not raw:
            return None
        content_type = request.headers.get("content-type") or ""
        if "form" in content_type:
            return await _form()
        if (not content_type) or "json" in content_type:
            return await request.json()
        return raw
    if isinstance(getattr(body_field, "field_info", None), params.Form):
        return await _form()
    raw = await request.body()
    if not raw:
        return None
    content_type = request.headers.get("content-type") or ""
    if (not content_type) or "json" in content_type:
        return await request.json()
    return raw


def _solved_values(solved: Any) -> dict[str, Any]:
    """Normalize FastAPI's solve_dependencies return (tuple vs SolvedDependency)."""
    if hasattr(solved, "errors") and hasattr(solved, "values"):
        if solved.errors:
            raise RequestValidationError(solved.errors)
        return dict(solved.values)
    values, errors, *_rest = solved
    if errors:
        raise RequestValidationError(errors)
    return dict(values)
