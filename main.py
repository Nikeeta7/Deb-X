from fastapi import FastAPI
from app.routers import (
    Phase2,
    # Phase3,
    Phase3_with_filters,
    Phase4,
    Phase4_methods,
    Phase5,
    Phase5_hybrid,
    Phase5_multistep,
)

app = FastAPI(title="DEB-X Backend", version="1.0")

# Include routers
app.include_router(Phase2.router, prefix="/phase2", tags=["Phase2"])
# app.include_router(Phase3.router, prefix="/phase3", tags=["Phase3"])
app.include_router(Phase3_with_filters.router, prefix="/phase3_filters", tags=["Phase3_with_filters"])
app.include_router(Phase4.router, prefix="/phase4_real", tags=["Phase4_real"])
app.include_router(Phase4_methods.router, prefix="/phase4_methods", tags=["Phase4_methods"])
app.include_router(Phase5.router, prefix="/phase5", tags=["Phase5"])
app.include_router(Phase5_hybrid.router, prefix="/phase5_hybrid", tags=["Phase5_hybrid"])
app.include_router(Phase5_multistep.router, prefix="/phase5_multistep", tags=["Phase5_multistep"])
