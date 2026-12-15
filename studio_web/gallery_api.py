import json
import select
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import closing
from pathlib import Path

from artwork import describe, index_work, trace_name
from fastapi import HTTPException
from fastapi.responses import Response
from library import tree, uid
from pydantic import BaseModel


class Cover(BaseModel):
    name: str


class Player:
    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None
        self.token = ""
        self.timer = None

    def stop(self):
        if self.timer:
            self.timer.cancel()
        if self.proc:
            self.proc.kill()
            self.proc.wait()
            self.proc.stdin.close()
            self.proc.stdout.close()
            self.proc = None
            self.tmp.cleanup()
        self.token = ""

    def expire(self, token):
        with self.lock:
            if self.token == token and time.monotonic() - self.used >= 179:
                self.stop()

    def receive(self):
        try:
            if not select.select([self.proc.stdout], [], [], 300)[0]:
                raise HTTPException(408, "校验超时")
            result = json.loads(self.proc.stdout.readline())
            if "error" in result:
                raise HTTPException(422, result["error"])
            self.used = time.monotonic()
            if self.timer:
                self.timer.cancel()
            self.timer = threading.Timer(180, self.expire, args=(self.token,))
            self.timer.daemon = True
            self.timer.start()
            return result
        except (ValueError, OSError) as exc:
            self.stop()
            raise HTTPException(422, "无法还原这份轨迹。") from exc
        except HTTPException:
            self.stop()
            raise

    def verify(self, key, root, paths, view):
        with self.lock:
            if self.proc:
                if (
                    self.key == key
                    and self.paths == paths
                    and self.final == view["finals"][0]
                ):
                    return {"token": self.token, "total": self.total}
                raise HTTPException(409, "另一幅作品正在回放，请先退出或稍后重试。")
            self.tmp = tempfile.TemporaryDirectory(prefix="brush-replay-")
            self.key, self.paths, self.final = key, paths, view["finals"][0]
            self.token = uid()
            args = [
                sys.executable,
                "-B",
                str(Path(__file__).with_name("replay_worker.py")),
                str(root),
                str(root / trace_name(paths)),
                str(root / self.final),
                self.tmp.name,
            ]
            self.proc = subprocess.Popen(
                args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=root.parents[2]
            )
            self.total = self.receive()["total"]
            return {"token": self.token, "total": self.total}


def install_gallery(app, lib, allowed):
    player = Player()

    def source(key):
        if key.startswith("rel:"):
            rel_root = Path("/Users/zmg/Documents/brush_studio/sessions").resolve()
            root = (rel_root / key[4:]).resolve()
            if not root.is_relative_to(rel_root) or not root.is_dir():
                raise HTTPException(404, "发布版作品目录不可用")
            return root, tree(root), ""
        with closing(lib.db()) as db:
            try:
                row = lib.lookup(db, key)
                if row["trash"] or row["state"] != "active":
                    raise HTTPException(409, "请先恢复作品。")
                root = lib.path(row)
                return root, tree(root), lib.manual(db, key)
            except (ValueError, OSError) as e:
                raise HTTPException(404, "作品目录不可用") from e

    @app.get("/library/work/{key:path}")
    def details(key: str):
        return describe(*source(key), allowed)

    @app.post("/library/work/{key}/cover")
    def set_cover(key: str, choice: Cover):
        with lib.lock, closing(lib.db()) as db:
            root, paths, _ = source(key)
            if choice.name and choice.name not in index_work(root, paths)["finals"]:
                raise HTTPException(422, "只能选择这幅作品的成图。")
            db.execute("INSERT OR REPLACE INTO covers VALUES (?,?)", (key, choice.name))
        return True

    @app.post("/library/work/{key}/verify")
    def verify(key: str):
        root, paths, manual = source(key)
        view = describe(root, paths, manual, allowed)
        if view["reason"]:
            raise HTTPException(422, view["reason"])
        return player.verify(key, root, paths, view)

    @app.post("/library/player/{token}/close")
    def stop(token: str):
        with player.lock:
            if token == player.token:
                player.stop()
        return True

    @app.get("/library/player/{token}/{index}")
    def frame(token: str, index: int):
        with player.lock:
            if not player.proc or player.token != token:
                raise HTTPException(410, "回放已释放，请重新校验。")
            root, paths, manual = source(player.key)
            if (
                paths != player.paths
                or index_work(root, paths, manual)["finals"][0] != player.final
            ):
                player.stop()
                raise HTTPException(409, "作品发生变化，请重新校验。")
            if not 0 <= index <= player.total:
                raise HTTPException(422)
            player.proc.stdin.write(f"{index}\n".encode())
            player.proc.stdin.flush()
            if player.receive()["index"] != index:
                raise HTTPException(409)
            return Response(
                (Path(player.tmp.name) / "frame.png").read_bytes(),
                media_type="image/png",
            )
