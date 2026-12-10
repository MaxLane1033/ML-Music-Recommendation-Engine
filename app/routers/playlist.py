from fastapi import APIRouter

from .. import labeled_playlist, schemas

router = APIRouter(prefix="/api/playlist", tags=["playlist"])


@router.get("", response_model=list[schemas.PlaylistSong])
def list_playlist_songs():
    """The hand-labeled playlist songs (used for picking seeds and showing labels in playlist mode)."""
    return labeled_playlist.SONGS
