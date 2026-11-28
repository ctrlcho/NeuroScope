"""캐시 경로. 중간 산출물(사전확률, 정상 기준 지도)은 프로젝트와 데이터 폴더를 더럽히지 않도록
홈 폴더의 mb_cache 에 둔다(MODULEB_CACHE 로 바꿀 수 있음). 지우고 다시 만들어도 되는 파일들이다."""
import os

CACHE_DIR = os.environ.get("MODULEB_CACHE", os.path.expanduser("~/mb_cache"))


def path(name: str) -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, name)
