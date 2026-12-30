"""The `keep_file_encoding` setting: the file tools keep the encoding and BOM of
the file they read, edit or rewrite. Every check compares the file byte for byte.
"""

from __future__ import annotations

import codecs
from pathlib import Path
from typing import Any

import pytest

from mistralai_vibe_local_harness.protocol import (
    RustRuntimeBuiltinToolCall,
    RustRuntimeBuiltinToolCallAction,
)
from mistralai_vibe_local_harness.vibe import _sandbox_helper
from mistralai_vibe_local_harness.vibe._file_tools import execute_file_tool
from mistralai_vibe_local_harness.vibe._runtime_config import (
    LocalRuntimeAdapterConfig,
    SessionWorkspace,
)

# "title=café", then one byte that is not UTF-8 (a cp1252 quote), then a line to edit.
DAMAGED = b"title=caf\xc3\xa9\njunk=\x92\nx=1\n"
CP1252 = "title=café\nx=1\n".encode("cp1252")
UTF8_BOM = codecs.BOM_UTF8 + "title=café\nx=1\n".encode()
UTF16_LE = codecs.BOM_UTF16_LE + "title=café\nx=1\n".encode("utf-16-le")
UTF16_BE = codecs.BOM_UTF16_BE + "title=café\nx=1\n".encode("utf-16-be")


def _run(tool: str, path: Path, *, keep: bool, **arguments: Any) -> dict[str, Any]:
    key = "file_path" if tool == "edit" else "path"
    if tool == "read_file":
        arguments = {"offset": 0, "limit": None, **arguments}
    return _sandbox_helper.run_file_tool({
        "tool": tool,
        "arguments": {key: str(path), **arguments},
        "keep_encoding": keep,
        "policy": {
            "cwd": str(path.parent),
            "roots": [str(path.parent)],
            "roots_are_a_boundary": True,
            "authorized": None,
        },
    })


def _file(tmp_path: Path, data: bytes) -> Path:
    path = tmp_path / "file.txt"
    path.write_bytes(data)
    return path


def _edit(path: Path, new: str, *, keep: bool, old: str = "x=1") -> dict[str, Any]:
    return _run("edit", path, keep=keep, old_string=old, new_string=new)


def _write(path: Path, content: str, *, keep: bool) -> dict[str, Any]:
    return _run("write_file", path, keep=keep, content=content)


# Setting off: what the tools did before the setting existed.


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (DAMAGED, DAMAGED.replace(b"x=1", "x=déjà".encode("cp1252"))),
        (CP1252, CP1252.replace(b"x=1", "x=déjà".encode("cp1252"))),
    ],
    ids=["damaged-utf8", "cp1252"],
)
def test_off_edit_is_unchanged(tmp_path: Path, before: bytes, after: bytes) -> None:
    path = _file(tmp_path, before)

    _edit(path, "x=déjà", keep=False)

    assert path.read_bytes() == after


@pytest.mark.parametrize("before", [DAMAGED, CP1252], ids=["damaged-utf8", "cp1252"])
def test_off_edit_keeps_the_codec_error(tmp_path: Path, before: bytes) -> None:
    path = _file(tmp_path, before)

    with pytest.raises(UnicodeEncodeError):
        _edit(path, "x=✅", keep=False)

    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "before", [UTF8_BOM, UTF16_LE, CP1252], ids=["utf8-bom", "utf16", "cp1252"]
)
def test_off_write_file_writes_plain_utf8(tmp_path: Path, before: bytes) -> None:
    path = _file(tmp_path, before)

    _write(path, "é\n", keep=False)

    assert path.read_bytes() == "é\n".encode()


# Setting on.


def test_damaged_utf8_stays_utf8_and_keeps_its_invalid_byte(tmp_path: Path) -> None:
    path = _file(tmp_path, DAMAGED)

    response = _edit(path, "x=déjà ✅", keep=True)

    assert path.read_bytes() == DAMAGED.replace(b"x=1", "x=déjà ✅".encode())
    assert response["previous_content"] is None


def test_what_read_file_shows_of_a_damaged_file_edit_finds(tmp_path: Path) -> None:
    path = _file(tmp_path, DAMAGED)

    shown = _run("read_file", path, keep=True)["result"]["content"]

    assert shown == "title=café\njunk=\ufffd\nx=1\n"
    _edit(path, "title=thé\n", old="title=café\n", keep=True)
    assert path.read_bytes() == DAMAGED.replace("café".encode(), "thé".encode())


def test_edit_refuses_to_replace_an_invalid_byte(tmp_path: Path) -> None:
    path = _file(tmp_path, DAMAGED)

    with pytest.raises(ValueError, match="not valid UTF-8"):
        _edit(path, "junk=none", old="junk=\ufffd", keep=True)

    assert path.read_bytes() == DAMAGED


def test_write_file_refuses_to_turn_an_invalid_byte_into_u_fffd(tmp_path: Path) -> None:
    path = _file(tmp_path, DAMAGED)

    with pytest.raises(ValueError, match="not valid UTF-8"):
        _write(path, "junk=\ufffd\n", keep=True)

    assert path.read_bytes() == DAMAGED


def test_read_and_edit_agree_when_the_cp1252_byte_is_far(tmp_path: Path) -> None:
    # "Ã©" in cp1252 is also valid UTF-8: the file as a whole decides.
    data = b"a=\xc3\xa9\n" + b"filler\n" * 2_000 + b"b=\xe9\xe9\xe9\n"
    path = _file(tmp_path, data)

    shown = _run("read_file", path, keep=True, limit=1)["result"]["content"]

    assert shown == "a=Ã©\n"
    _edit(path, "a=1", old="a=Ã©", keep=True)
    assert path.read_bytes() == data.replace(b"a=\xc3\xa9", b"a=1")


@pytest.mark.parametrize(
    "before",
    [CP1252, b"a=1\njunk=\x92\nx=1\n", codecs.BOM_UTF8 + b"\x92\nx=1\n"],
    ids=["cp1252", "ascii-and-one-byte", "bom-and-one-byte"],
)
def test_other_files_are_not_taken_for_damaged_utf8(
    tmp_path: Path, before: bytes
) -> None:
    path = _file(tmp_path, before)

    _edit(path, "x=é", keep=True)

    assert path.read_bytes() == before.replace(b"x=1", b"x=\xe9")


@pytest.mark.parametrize(
    ("before", "codec"),
    [(CP1252, "cp1252"), (b"a=\x92\nx=1\n", "cp1252")],
    ids=["cp1252", "ascii-and-one-byte"],
)
def test_text_that_does_not_fit_is_refused(
    tmp_path: Path, before: bytes, codec: str
) -> None:
    path = _file(tmp_path, before)

    for act in (
        lambda: _edit(path, "x=✅", keep=True),
        lambda: _write(path, "✅\n", keep=True),
    ):
        with pytest.raises(ValueError, match=f"encoded as {codec}") as refused:
            act()
        assert not isinstance(refused.value, UnicodeError)
        assert path.read_bytes() == before


@pytest.mark.parametrize(
    ("before", "bom", "codec"),
    [
        (UTF8_BOM, codecs.BOM_UTF8, "utf-8"),
        (UTF16_LE, codecs.BOM_UTF16_LE, "utf-16-le"),
        (UTF16_BE, codecs.BOM_UTF16_BE, "utf-16-be"),
        (CP1252, b"", "cp1252"),
    ],
    ids=["utf8-bom", "utf16-le", "utf16-be", "cp1252"],
)
def test_write_file_and_edit_keep_encoding_and_bom(
    tmp_path: Path, before: bytes, bom: bytes, codec: str
) -> None:
    path = _file(tmp_path, before)

    _edit(path, "x=2", keep=True)

    assert path.read_bytes() == bom + "title=café\nx=2\n".encode(codec)

    response = _write(path, "né\n", keep=True)

    assert path.read_bytes() == bom + "né\n".encode(codec)
    assert response["result"]["bytes_written"] == len(path.read_bytes())


def test_write_file_keeps_crlf_and_writes_one_bom(tmp_path: Path) -> None:
    path = _file(tmp_path, codecs.BOM_UTF8 + b"a\r\nb\r\n")

    _write(path, "\ufeffc\nd\n", keep=True)

    assert path.read_bytes() == codecs.BOM_UTF8 + b"c\r\nd\r\n"


@pytest.mark.parametrize(
    "before",
    [None, b"", "é\n".encode(), b"\x00\x01\xe9", b"\x01\x02\xe9"],
    ids=["new", "empty", "utf8", "binary-nul", "binary-control"],
)
def test_write_file_is_unchanged_for_other_files(
    tmp_path: Path, before: bytes | None
) -> None:
    path = tmp_path / "file.txt"
    if before is not None:
        path.write_bytes(before)

    _write(path, "é ✅\n", keep=True)

    assert path.read_bytes() == "é ✅\n".encode()


def test_write_file_is_unchanged_for_a_file_over_the_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_sandbox_helper, "MAX_EDIT_FILE_SIZE_BYTES", 4)
    path = _file(tmp_path, CP1252)

    _write(path, "é\n", keep=True)

    assert path.read_bytes() == "é\n".encode()


def test_read_and_edit_agree_when_the_invalid_byte_is_past_the_window(
    tmp_path: Path,
) -> None:
    data = b"a=\xc3\xa9\n" + b"filler\n" * 2_000 + b"junk=\x92\n"
    path = _file(tmp_path, data)

    shown = _run("read_file", path, keep=True, limit=1)["result"]["content"]
    _edit(path, "a=è", old=shown.removesuffix("\n"), keep=True)

    assert path.read_bytes() == data.replace(b"a=\xc3\xa9", "a=è".encode())


@pytest.mark.parametrize(
    "before",
    ["title=café\nx=1\n".encode(), "title=café\r\nx=1\r\n".encode()],
    ids=["lf", "crlf"],
)
def test_plain_utf8_reads_and_edits_the_same_with_the_setting_on(
    tmp_path: Path, before: bytes
) -> None:
    outcomes = []
    for keep in (False, True):
        path = _file(tmp_path, before)
        read = _run("read_file", path, keep=keep)
        edited = _edit(path, "x=é ✅", keep=keep)
        outcomes.append((read, edited, path.read_bytes()))

    assert outcomes[0] == outcomes[1]
    assert outcomes[1][2] == before.replace(b"x=1", "x=é ✅".encode())


def test_edit_keeps_the_crlf_of_a_damaged_file(tmp_path: Path) -> None:
    data = DAMAGED.replace(b"\n", b"\r\n")
    path = _file(tmp_path, data)

    _edit(path, "x=2\ny=3", keep=True)

    assert path.read_bytes() == data.replace(b"x=1", b"x=2\r\ny=3")


@pytest.mark.asyncio
@pytest.mark.parametrize("keep", [False, True])
async def test_the_setting_of_a_session_reaches_the_file_tools(
    tmp_path: Path, keep: bool
) -> None:
    path = _file(tmp_path, UTF8_BOM)
    config = LocalRuntimeAdapterConfig(
        workspace=SessionWorkspace(cwd=tmp_path, roots=(tmp_path,)),
        keep_file_encoding=keep,
    )

    await execute_file_tool(
        RustRuntimeBuiltinToolCallAction(
            action_id="action",
            turn_id="turn",
            call_id="call",
            call=RustRuntimeBuiltinToolCall(
                name="file_system.write_file",
                arguments={"path": str(path), "content": "é\n"},
            ),
        ),
        config,
    )

    bom = codecs.BOM_UTF8 if keep else b""
    assert path.read_bytes() == bom + "é\n".encode()
