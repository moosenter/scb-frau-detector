from pydantic import BaseModel, Field
from typing import Optional

class Transaction(BaseModel):
    time_ind: int
    transac_type: str
    amount: float
    src_acc: str
    src_bal: float
    src_new_bal: float
    dst_acc: str
    dst_bal: Optional[float] = None
    dst_new_bal: Optional[float] = None
    is_flagged_fraud: int = Field(0, description="1 if flagged by rules, e.g., >200k")

class FraudRecord(BaseModel):
    id: str
    time_ind: int
    transac_type: str
    amount: float
    src_acc: str
    dst_acc: str
    proba: float
    prediction: int
    status: str = "new"