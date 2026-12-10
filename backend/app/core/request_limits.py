from fastapi import HTTPException, Request


MAX_BIOMETRIC_REQUEST_BYTES = 32 * 1024 * 1024


async def read_bounded_request_body(
    request: Request,
    max_bytes: int = MAX_BIOMETRIC_REQUEST_BYTES,
) -> bytes:
    content_length = request.headers.get("content-length")
    declared_length = None
    if content_length is not None:
        try:
            declared_length = int(content_length)
        except ValueError as error:
            raise HTTPException(status_code=400, detail="Invalid Content-Length.") from error
        if declared_length < 0:
            raise HTTPException(status_code=400, detail="Invalid Content-Length.")
        if declared_length > max_bytes:
            raise HTTPException(status_code=413, detail="Biometric request exceeds the size limit.")

    chunks = []
    total_bytes = 0
    async for chunk in request.stream():
        total_bytes += len(chunk)
        if total_bytes > max_bytes:
            raise HTTPException(status_code=413, detail="Biometric request exceeds the size limit.")
        chunks.append(chunk)
    if declared_length is not None and total_bytes != declared_length:
        raise HTTPException(status_code=400, detail="Request body length is invalid.")
    return b"".join(chunks)


def request_with_body(request: Request, body: bytes) -> Request:
    has_been_read = False

    async def receive():
        nonlocal has_been_read
        if has_been_read:
            return {"type": "http.request", "body": b"", "more_body": False}
        has_been_read = True
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(request.scope, receive)
