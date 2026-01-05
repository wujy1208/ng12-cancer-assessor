from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    google_cloud_project: str
    vertex_ai_location: str = "us-central1"
    google_application_credentials: str = "./service-account-key.json"
    chroma_db_path: str = "./chroma_db"
    patients_json_path: str = "./patients.json"

    class Config:
        env_file = ".env"
        case_sensitive = False


settings = Settings()
