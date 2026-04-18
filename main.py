import asyncio
import fcntl
import hashlib
import json
import math
import os
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from helpers import execute_code, get_code
from questions import build_benchmark_inputs

app = FastAPI()

ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = Path("/workspace")
TMP_ROOT = WORKSPACE_ROOT / "tmp"
HF_HOME = WORKSPACE_ROOT / "hf"
UV_CACHE_DIR = WORKSPACE_ROOT / "uv_cache"
VENVS_ROOT = WORKSPACE_ROOT / "venvs"
BASE_VENV = VENVS_ROOT / "base"
BASE_PYTHON = BASE_VENV / "bin" / "python"
CACHE_VENVS_ROOT = VENVS_ROOT / "cache"

LOCK_PATH = TMP_ROOT / "benchmark.lock"
FINAL_BENCHMARK_PATH = ROOT / "data" / "benchmark_final.json"
SUBMIT_FINAL_SECRET = "thisisapassword"

PUBLIC_BENCHMARKS = {
    "select": ROOT / "data" / "benchmark_select.json",
    "filters": ROOT / "data" / "benchmark_filters.json",
    "joins": ROOT / "data" / "benchmark_joins.json",
    "window_functions": ROOT / "data" / "benchmark_window_functions.json",
    "aggregations": ROOT / "data" / "benchmark_aggregations.json",
    "full_pipeline": ROOT / "data" / "benchmark_full_pipeline.json",
}




def _build_questions(path: Path) -> list[dict]:
    return build_benchmark_inputs(path)


def _with_absolute_dataset_paths(question: dict) -> dict:
    question = dict(question)
    datasets = {}

    for name, dataset in question["datasets"].items():
        dataset = dict(dataset)
        file_path = Path(dataset["file_name"])
        if not file_path.is_absolute():
            dataset["file_name"] = str((ROOT / file_path).resolve())
        datasets[name] = dataset

    question["datasets"] = datasets
    return question


def load_questions_from_path(path: Path) -> list[dict]:
    return [_with_absolute_dataset_paths(q) for q in _build_questions(path)]


questions = [_with_absolute_dataset_paths(q) for q in _build_questions(PUBLIC_BENCHMARKS["select"])]
final_questions = load_questions_from_path(FINAL_BENCHMARK_PATH)


class RunRepoRequest(BaseModel):
    repo_url: str
    benchmark: str | None = None


class SubmitFinalRequest(BaseModel):
    repo_url: str
    secret: str


class GeneratedAnswer(BaseModel):
    id: str
    question: str
    code: str
    generation_duration_seconds: float
    peak_ram_mb: float
    peak_gpu_mb: float


class ExecutedAnswer(BaseModel):
    id: str
    stdout: str
    stderr: str
    success: bool
    execution_duration_seconds: float
    exact_match: bool | None = None
    generated_hash: str | None = None
    gold_hash: str | None = None
    generated_shape: dict | None = None
    gold_shape: dict | None = None
    generated_columns: list[str] | None = None
    gold_columns: list[str] | None = None


class RunRepoResponse(BaseModel):
    generator_pid: int
    repo_dir: str
    env_dir: str
    url: str
    generated_answers: list[GeneratedAnswer]
    executed_answers: list[ExecutedAnswer]
    generator_logs: str


class SubmitFinalResponse(BaseModel):
    score: float


class ErrorResponse(BaseModel):
    detail: str


class BusyResponse(BaseModel):
    detail: str


def ensure_workspace_dirs() -> None:
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    HF_HOME.mkdir(parents=True, exist_ok=True)
    UV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    VENVS_ROOT.mkdir(parents=True, exist_ok=True)
    CACHE_VENVS_ROOT.mkdir(parents=True, exist_ok=True)


def uv_env() -> dict[str, str]:
    env = os.environ.copy()
    env["TMPDIR"] = str(TMP_ROOT)
    env["HF_HOME"] = str(HF_HOME)
    env["UV_CACHE_DIR"] = str(UV_CACHE_DIR)
    env["UV_LINK_MODE"] = "copy"
    return env


def get_free_port() -> int:
    sock = socket.socket()
    sock.bind(("", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def read_text_file(path: Path | None) -> str:
    if path is None or not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def acquire_benchmark_lock():
    ensure_workspace_dirs()
    lock_file = open(LOCK_PATH, "w")
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return lock_file
    except BlockingIOError:
        lock_file.close()
        return None


def get_stream_benchmark_questions(name: str | None) -> tuple[str, list[dict]]:
    if name is None:
        return "default", questions

    path = PUBLIC_BENCHMARKS.get(name)
    if path is None:
        allowed = ", ".join(PUBLIC_BENCHMARKS)
        raise HTTPException(
            status_code=400,
            detail=f"Invalid benchmark. Allowed values: {allowed}",
        )

    return name, load_questions_from_path(path)


def clone_repo(repo_url: str) -> Path:
    ensure_workspace_dirs()
    repo_dir = Path(tempfile.mkdtemp(prefix="submission_", dir=TMP_ROOT))
    result = subprocess.run(
        ["git", "clone", repo_url, str(repo_dir)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        shutil.rmtree(repo_dir, ignore_errors=True)
        raise HTTPException(
            status_code=500,
            detail=result.stderr.strip() or result.stdout.strip(),
        )
    return repo_dir


def ensure_base_env() -> None:
    ensure_workspace_dirs()

    if BASE_PYTHON.exists():
        return

    result = subprocess.run(
        ["uv", "venv", str(BASE_VENV)],
        capture_output=True,
        text=True,
        env=uv_env(),
    )
    if result.returncode != 0:
        raise HTTPException(status_code=500, detail=result.stderr.strip() or result.stdout.strip())

    result = subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(BASE_PYTHON),
            "fastapi",
            "uvicorn",
            "polars",
            "pandas",
            "numpy",
            "requests",
            "pydantic",
        ],
        capture_output=True,
        text=True,
        env=uv_env(),
    )
    if result.returncode != 0:
        raise HTTPException(status_code=500, detail=result.stderr.strip() or result.stdout.strip())


def dependency_fingerprint(repo_dir: Path) -> str:
    requirements = repo_dir / "requirements.txt"
    pyproject = repo_dir / "pyproject.toml"
    lock = repo_dir / "uv.lock"

    hasher = hashlib.sha256()
    hasher.update(subprocess.check_output([str(BASE_PYTHON), "--version"], env=uv_env()))
    hasher.update(
        subprocess.check_output(
            ["uv", "pip", "freeze", "--python", str(BASE_PYTHON)],
            env=uv_env(),
        )
    )

    if requirements.exists():
        hasher.update(b"requirements.txt\n")
        hasher.update(requirements.read_bytes())

    if pyproject.exists():
        hasher.update(b"pyproject.toml\n")
        hasher.update(pyproject.read_bytes())

    if lock.exists():
        hasher.update(b"uv.lock\n")
        hasher.update(lock.read_bytes())

    return hasher.hexdigest()


def ensure_cached_env(repo_dir: Path) -> Path:
    ensure_base_env()

    env_dir = CACHE_VENVS_ROOT / dependency_fingerprint(repo_dir)
    python_path = env_dir / "bin" / "python"

    if python_path.exists():
        return env_dir

    result = subprocess.run(
        [str(BASE_PYTHON), "-m", "venv", str(env_dir)],
        capture_output=True,
        text=True,
        env=uv_env(),
    )
    if result.returncode != 0:
        raise HTTPException(status_code=500, detail=result.stderr.strip() or result.stdout.strip())

    requirements = repo_dir / "requirements.txt"
    pyproject = repo_dir / "pyproject.toml"
    lock = repo_dir / "uv.lock"

    if requirements.exists():
        result = subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(python_path),
                "-r",
                str(requirements),
            ],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            env=uv_env(),
        )
        if result.returncode != 0:
            shutil.rmtree(env_dir, ignore_errors=True)
            raise HTTPException(status_code=500, detail=result.stderr.strip() or result.stdout.strip())
    elif pyproject.exists():
        env = uv_env()
        env["UV_PROJECT_ENVIRONMENT"] = str(env_dir)

        cmd = ["uv", "sync"]
        if lock.exists():
            cmd.append("--frozen")

        result = subprocess.run(
            cmd,
            cwd=repo_dir,
            capture_output=True,
            text=True,
            env=env,
        )
        if result.returncode != 0:
            shutil.rmtree(env_dir, ignore_errors=True)
            raise HTTPException(status_code=500, detail=result.stderr.strip() or result.stdout.strip())

    return env_dir


def install_repo_dependencies(repo_dir: Path) -> Path:
    return ensure_cached_env(repo_dir)


def start_submission_server(repo_dir: Path, env_dir: Path, port: int, quiet: bool = False):
    log_path = None if quiet else repo_dir / "server.log"
    python_path = env_dir / "bin" / "python"
    cmd = [
        str(python_path),
        "-m",
        "uvicorn",
        "main:app",
        "--host",
        "0.0.0.0",
        "--port",
        str(port),
        "--timeout-keep-alive",
        "1200",
    ]

    env = uv_env()
    env["HF_HUB_DISABLE_XET"] = "1"

    log_target = subprocess.DEVNULL if quiet else open(log_path, "w")

    process = subprocess.Popen(
        cmd,
        cwd=repo_dir,
        stdout=log_target,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )

    if log_target is not subprocess.DEVNULL:
        log_target.close()

    return process, f"http://127.0.0.1:{port}", log_path


def wait_until_up(process: subprocess.Popen, url: str, log_path: Path | None, timeout: float = 3600.0) -> None:
    deadline = time.time() + timeout

    while time.time() < deadline:
        if process.poll() is not None:
            logs = read_text_file(log_path)
            raise HTTPException(
                status_code=500,
                detail=logs or "Submission server exited before startup",
            )

        try:
            response = requests.get(url, timeout=0.5)
            if response.ok:
                return
        except requests.RequestException:
            pass

        time.sleep(0.3)

    logs = read_text_file(log_path)
    raise HTTPException(
        status_code=500,
        detail=logs or "Submission server did not start in time",
    )


def parse_execution_stdout(stdout: str) -> dict | None:
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    if not lines:
        return None

    try:
        return json.loads(lines[-1])
    except json.JSONDecodeError:
        return None


def compare_execution_results(question_id: str, generated_execution, gold_execution) -> ExecutedAnswer:
    if not generated_execution.success:
        return ExecutedAnswer(
            id=question_id,
            stdout=generated_execution.stdout,
            stderr=generated_execution.stderr,
            success=False,
            execution_duration_seconds=generated_execution.duration_seconds,
            exact_match=False,
        )

    if not gold_execution.success:
        return ExecutedAnswer(
            id=question_id,
            stdout=generated_execution.stdout,
            stderr=gold_execution.stderr,
            success=False,
            execution_duration_seconds=generated_execution.duration_seconds,
            exact_match=None,
        )

    generated_payload = parse_execution_stdout(generated_execution.stdout)
    gold_payload = parse_execution_stdout(gold_execution.stdout)

    if generated_payload is None or gold_payload is None:
        return ExecutedAnswer(
            id=question_id,
            stdout=generated_execution.stdout,
            stderr=generated_execution.stderr,
            success=False,
            execution_duration_seconds=generated_execution.duration_seconds,
            exact_match=False,
        )

    exact_match = (
        generated_payload["hash"] == gold_payload["hash"]
        and generated_payload["shape"] == gold_payload["shape"]
        and generated_payload["columns"] == gold_payload["columns"]
    )

    return ExecutedAnswer(
        id=question_id,
        stdout=generated_execution.stdout,
        stderr=generated_execution.stderr,
        success=True,
        execution_duration_seconds=generated_execution.duration_seconds,
        exact_match=exact_match,
        generated_hash=generated_payload["hash"],
        gold_hash=gold_payload["hash"],
        generated_shape=generated_payload["shape"],
        gold_shape=gold_payload["shape"],
        generated_columns=generated_payload["columns"],
        gold_columns=gold_payload["columns"],
    )


def run_single_question(process: subprocess.Popen, base_url: str, question: dict) -> tuple[GeneratedAnswer, ExecutedAnswer]:
    generation = get_code(
        pid=process.pid,
        base_url=base_url,
        message=question["question"],
        schema=question["datasets"],
    )

    generated_answer = GeneratedAnswer(
        id=question["id"],
        question=question["question"],
        code=generation.response_text,
        generation_duration_seconds=generation.duration_seconds,
        peak_ram_mb=generation.peak_ram_mb,
        peak_gpu_mb=generation.peak_gpu_mb,
    )

    generated_execution = execute_code(generated_answer.code, question["datasets"], ROOT)
    gold_execution = execute_code(question["gold_code"], question["datasets"], ROOT)
    executed_answer = compare_execution_results(question["id"], generated_execution, gold_execution)

    return generated_answer, executed_answer


def generate_answers_from_repo(pid: int, base_url: str, benchmark_questions: list[dict]) -> list[GeneratedAnswer]:
    generated_answers = []

    for question in benchmark_questions:
        generation = get_code(
            pid=pid,
            base_url=base_url,
            message=question["question"],
            schema=question["datasets"],
        )
        generated_answers.append(
            GeneratedAnswer(
                id=question["id"],
                question=question["question"],
                code=generation.response_text,
                generation_duration_seconds=generation.duration_seconds,
                peak_ram_mb=generation.peak_ram_mb,
                peak_gpu_mb=generation.peak_gpu_mb,
            )
        )

    return generated_answers


def execute_answers(
    generated_answers: list[GeneratedAnswer],
    benchmark_questions: list[dict],
) -> tuple[list[ExecutedAnswer], float]:
    executed_answers = []
    total_execution_duration_seconds = 0.0

    for generated_answer, question in zip(generated_answers, benchmark_questions, strict=True):
        generated_execution = execute_code(generated_answer.code, question["datasets"], ROOT)
        gold_execution = execute_code(question["gold_code"], question["datasets"], ROOT)

        total_execution_duration_seconds += generated_execution.duration_seconds
        executed_answers.append(
            compare_execution_results(
                question["id"],
                generated_execution,
                gold_execution,
            )
        )

    return executed_answers, total_execution_duration_seconds


def geometric_mean(values: list[float]) -> float:
    return math.exp(sum(math.log(value) for value in values) / len(values))


def clamp_gain(value: float, minimum: float = 1e-6, maximum: float = 2.0) -> float:
    return max(min(value, maximum), minimum)


def compute_submit_final_score(
    generated_answers: list[GeneratedAnswer],
    executed_answers: list[ExecutedAnswer],
) -> float:
    correct_count = sum(
        1 for answer in executed_answers if answer.success and answer.exact_match
    )

    if correct_count == 0:
        return 0.0

    total_generation_seconds = sum(
        answer.generation_duration_seconds for answer in generated_answers
    )
    avg_gpu_mb = (
        sum(answer.peak_gpu_mb for answer in generated_answers) / len(generated_answers)
        if generated_answers
        else 0.0
    )
    avg_ram_mb = (
        sum(answer.peak_ram_mb for answer in generated_answers) / len(generated_answers)
        if generated_answers
        else 0.0
    )

    denominator = (
        max(total_generation_seconds, 1e-6)
        * max(avg_gpu_mb, 1e-6) ** 0.1
        * max(avg_ram_mb, 1e-6) ** 0.01
    )

    return round(correct_count / denominator, 6)


def sse_event(event: str, data: dict) -> str:
    print(f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n")
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post(
    "/run-repo",
    response_model=RunRepoResponse,
    responses={409: {"model": BusyResponse}},
)
def run_repo(payload: RunRepoRequest) -> RunRepoResponse:
    lock_file = acquire_benchmark_lock()
    if lock_file is None:
        raise HTTPException(status_code=409, detail="A benchmark is already running")

    repo_dir = None
    env_dir = None
    process = None
    log_path = None

    try:
        repo_dir = clone_repo(payload.repo_url)
        env_dir = install_repo_dependencies(repo_dir)

        port = get_free_port()
        process, base_url, log_path = start_submission_server(repo_dir, env_dir, port)
        wait_until_up(process, f"{base_url}/", log_path)

        generated_answers = generate_answers_from_repo(process.pid, base_url, questions)
        executed_answers, _ = execute_answers(generated_answers, questions)
        logs = read_text_file(log_path)

        return RunRepoResponse(
            generator_pid=process.pid,
            repo_dir=str(repo_dir),
            env_dir=str(env_dir),
            url=base_url,
            generated_answers=generated_answers,
            executed_answers=executed_answers,
            generator_logs=logs,
        )

    except HTTPException:
        raise
    except Exception as e:
        logs = read_text_file(log_path)
        raise HTTPException(status_code=500, detail=logs or str(e))
    finally:
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()

        if repo_dir is not None:
            shutil.rmtree(repo_dir, ignore_errors=True)

        lock_file.close()


@app.post(
    "/submit_final",
    responses={
        403: {"model": ErrorResponse},
        409: {"model": BusyResponse},
    },
)
async def submit_final(payload: SubmitFinalRequest):
    print(payload.secret)
    if payload.secret != SUBMIT_FINAL_SECRET:
        raise HTTPException(status_code=403, detail="Forbidden")
 
    lock_file = acquire_benchmark_lock()
    if lock_file is None:
        raise HTTPException(status_code=409, detail="A benchmark is already running")
 
    total = len(final_questions)
 
    async def event_generator():
        repo_dir = None
        env_dir = None
        process = None
 
        try:
            yield sse_event(
                "status",
                {"step": "cloning", "message": "Cloning repository"},
            )
            repo_dir = clone_repo(payload.repo_url)
 
            yield sse_event(
                "status",
                {"step": "preparing_env", "message": "Preparing environment"},
            )
            env_dir = install_repo_dependencies(repo_dir)
 
            port = get_free_port()
            yield sse_event(
                "status",
                {"step": "starting_server", "message": "Starting server"},
            )
            process, base_url, _ = start_submission_server(
                repo_dir, env_dir, port, quiet=True
            )
            wait_until_up(process, f"{base_url}/", None)
 
            yield sse_event(
                "status",
                {"step": "server_ready", "message": "Submission server is ready"},
            )
 
            generated_answers: list[GeneratedAnswer] = []
            executed_answers: list[ExecutedAnswer] = []
 
            for index, question in enumerate(final_questions, start=1):
                # Notify progress WITHOUT revealing question id/text
                yield sse_event(
                    "progress",
                    {
                        "step": "question_started",
                        "index": index,
                        "total": total,
                    },
                )
 
                generated_answer, executed_answer = run_single_question(
                    process, base_url, question
                )
                generated_answers.append(generated_answer)
                executed_answers.append(executed_answer)
 
                # Notify completion of this question - ONLY aggregated signal,
                # no question id, no generated code, no stdout/stderr.
                yield sse_event(
                    "progress",
                    {
                        "step": "question_done",
                        "index": index,
                        "total": total,
                        "correct_so_far": sum(
                            1
                            for a in executed_answers
                            if a.success and a.exact_match
                        ),
                    },
                )
 
                await asyncio.sleep(0)
 
            score = compute_submit_final_score(generated_answers, executed_answers)
 
            yield sse_event(
                "done",
                {"success": True, "score": score},
            )
 
        except HTTPException as exc:
            yield sse_event(
                "error",
                {"message": exc.detail if exc.status_code == 403 else "Submission failed"},
            )
        except Exception:
            yield sse_event(
                "error",
                {"message": "Submission failed"},
            )
        finally:
            if process is not None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
 
            if repo_dir is not None:
                shutil.rmtree(repo_dir, ignore_errors=True)
 
            lock_file.close()
 
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
 

@app.post(
    "/run-repo-stream",
    responses={
        400: {"model": ErrorResponse},
        409: {"model": BusyResponse},
    },
)
async def run_repo_stream(payload: RunRepoRequest):
    benchmark_name, stream_questions = get_stream_benchmark_questions(payload.benchmark)

    lock_file = acquire_benchmark_lock()
    if lock_file is None:
        raise HTTPException(status_code=409, detail="A benchmark is already running")

    async def event_generator():
        repo_dir = None
        env_dir = None
        process = None
        log_path = None
        base_url = None

        try:
            yield sse_event(
                "status",
                {
                    "step": "cloning",
                    "message": "Cloning repository",
                    "benchmark": benchmark_name,
                },
            )
            repo_dir = clone_repo(payload.repo_url)

            yield sse_event(
                "status",
                {
                    "step": "preparing_env",
                    "message": "Preparing environment",
                    "benchmark": benchmark_name,
                },
            )
            env_dir = install_repo_dependencies(repo_dir)

            port = get_free_port()
            yield sse_event(
                "status",
                {
                    "step": "starting_server",
                    "message": f"Starting server on port {port}",
                    "benchmark": benchmark_name,
                },
            )
            process, base_url, log_path = start_submission_server(repo_dir, env_dir, port)

            wait_until_up(process, f"{base_url}/", log_path)
            yield sse_event(
                "status",
                {
                    "step": "server_ready",
                    "message": "Submission server is ready",
                    "benchmark": benchmark_name,
                },
            )

            for question in stream_questions:
                yield sse_event(
                    "status",
                    {
                        "step": "question_started",
                        "benchmark": benchmark_name,
                        "question_id": question["id"],
                        "question": question["question"],
                    },
                )

                generated_answer, executed_answer = run_single_question(process, base_url, question)

                yield sse_event(
                    "question_result",
                    {
                        "benchmark": benchmark_name,
                        "question_id": question["id"],
                        "question": question["question"],
                        "generated_answer": generated_answer.model_dump(),
                        "executed_answer": executed_answer.model_dump(),
                    },
                )

                await asyncio.sleep(0)

            logs = read_text_file(log_path)
            yield sse_event(
                "done",
                {
                    "success": True,
                    "benchmark": benchmark_name,
                    "repo_dir": str(repo_dir) if repo_dir else None,
                    "env_dir": str(env_dir) if env_dir else None,
                    "generator_pid": process.pid if process else None,
                    "url": base_url,
                    "generator_logs": logs,
                },
            )

        except Exception as e:
            logs = read_text_file(log_path)
            yield sse_event(
                "error",
                {
                    "benchmark": benchmark_name,
                    "message": str(e),
                    "generator_logs": logs,
                },
            )
        finally:
            if process is not None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()

            if repo_dir is not None:
                shutil.rmtree(repo_dir, ignore_errors=True)

            lock_file.close()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )