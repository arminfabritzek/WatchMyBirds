"""Concrete nightly jobs registered with web.services.nightly_job_hub."""

from web.services.nightly_jobs.aesthetic_tagger_job import AestheticTaggerJob
from web.services.nightly_jobs.clips_job import ClipsJob
from web.services.nightly_jobs.crop_resolution_job import CropResolutionJob
from web.services.nightly_jobs.photo_features_job import PhotoFeaturesJob
from web.services.nightly_jobs.retention_job import RetentionJob
from web.services.nightly_jobs.sharpness_job import SharpnessJob
from web.services.nightly_jobs.species_board_job import SpeciesBoardJob
from web.services.nightly_jobs.thinning_job import ThinningJob

__all__ = [
    "AestheticTaggerJob",
    "ClipsJob",
    "CropResolutionJob",
    "PhotoFeaturesJob",
    "RetentionJob",
    "SharpnessJob",
    "SpeciesBoardJob",
    "ThinningJob",
]
