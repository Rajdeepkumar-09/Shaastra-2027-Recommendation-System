"""Unit tests for strict allowlist src/etl/anonymize.py."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
import pytest

from src.etl.anonymize import TABLE_ALLOWLIST, hmac_hash, main, run_anonymization

SYNTH_SALT = "unit-test-local-salt-2027-strong"

FORBIDDEN_QUASI_ID_COLS: tuple[str, ...] = (
    "principalName",
    "teacherName",
    "principalGender",
    "vehicleNumber",
    "iohId",
    "companyName",
    "institutionName",
    "designation",
    "googleId",
    "restEmails",
    "hostel",
    "passportId",
    "orderNotes",
    "unexpectedExtraCol",
)


def _write_raw_synthetic_zip(zip_path: Path) -> None:
    """Create a synthetic zip containing fake PII and extra quasi-identifier columns."""
    files: dict[str, str] = {
        "User.csv": (
            "id,shaastraID,name,email,phone,address,dob,aadharPath,disabilityCertUrl,"
            "googleId,institutionName,companyName,designation,hostel,unexpectedExtraCol,"
            "role,isIITM,type,class,course,specialization,yearOfGraduation,profession,"
            "referralSource,schoolClass,createdAt,updatedAt\n"
            "u-101,SHAA-0001,Alice Synth,  Alice.Synth@Example.TEST  ,9876543210,"
            "12 Fake Street Chennai,2004-05-10,/uploads/aadhar_1.pdf,/uploads/dis_1.pdf,"
            "gid-999,Fake Institute,FakeCorp,Intern,Mandakini,surprise-val,"
            "USER,f,STUDENT,COLLEGE,B.Tech,AIML,2027,,instagram,,2026-12-01,2026-12-02\n"
        ),
        "WorkshopPurchase.csv": (
            "id,shaastraID,combo,amount,paymentState,paid,razorpayOrderId,razorpayPaymentId,"
            "razorpaySignature,orderNotes,restEmails,unexpectedExtraCol,createdAt,updatedAt\n"
            "pur-1,shaa-0001,2_WORKSHOPS,1331,SUCCESS,t,order_FAKE1,pay_FAKE1,"
            "sig_FAKE1,leave near gate,extra@example.test,leak,2026-12-10,2026-12-10\n"
        ),
        "WorkshopPurchaseItem.csv": (
            "id,purchaseId,eventID,price,unexpectedExtraCol\n"
            "wpi-1,pur-1,ws-ai-voice,649,extra\n"
        ),
        "UnstopRegistration.csv": (
            "name,email,phone,eventID,importedAt,institutionName,unexpectedExtraCol\n"
            "Alice Synth,alice.synth@example.test,9876543210,ws-quantum-01,2026-12-10,"
            "Fake College,extra\n"
        ),
        "Passport.csv": (
            "passportId,shaastraID,passportType,passportGroup,amount,paymentState,paid,"
            "onlinePurchase,razorpayPaymentId,hostel,orderNotes,unexpectedExtraCol,createdAt,updatedAt\n"
            "pass-raw-1,SHAA-0001,SILVER,TECH,599,SUCCESS,t,t,pay_FAKE2,Tapti,"
            "vip note,extra,2026-12-09,2026-12-09\n"
        ),
        "Accommodation.csv": (
            "shaastraID,email,name,phone,emergencyContact,idProofPath,hostel,restEmails,"
            "orderNotes,arrivalDate,departureDate,eventName,amount,couponCode,"
            "couponDiscountPercent,paid,paymentState,accommodationDates,numberOfPeople,"
            "unexpectedExtraCol,createdAt,updatedAt\n"
            "SHAA-0001,alice.synth@example.test,Alice Synth,9876543210,9123456789,"
            "/uploads/id.png,Godavari,other@example.test,call me,2027-01-02,2027-01-04,"
            "Shaastra,1200,EARLY10,10,t,SUCCESS,\"2027-01-02, 2027-01-03\",1,"
            "extra,2026-12-08,2026-12-08\n"
        ),
        "IOHReg.csv": (
            "userId,iohId,email,name,phone,disabilityCertificatePath,principalName,"
            "teacherName,principalGender,vehicleNumber,companyName,institutionName,"
            "designation,googleId,restEmails,hostel,passportId,orderNotes,unexpectedExtraCol,"
            "verificationStatus,isPresent,registeredAt,verifiedAt,isPersonWithDisability,"
            "selectedSlot,registerType,individualCategory,companySector,departmentName,"
            "otherProfession,groupType,adultCount,childCount,instituteCategory,studentCount,teacherCount\n"
            "WRONG-UID-999,IOH-RAW-77,ALICE.SYNTH@example.test,Alice Synth,9876543210,"
            "/docs/cert.pdf,Mr Principal,Ms Teacher,MALE,TN01AB1234,FakeCorp,Fake School,"
            "Lead,gid-888,team@example.test,Cauvery,pass-99,rush,extra,"
            "VERIFIED,t,2026-12-11,2026-12-12,t,3jan_forenoon,INDIVIDUAL,COLLEGE,IT,"
            "AI Lab contact alice.synth@example.test,call 9876543210,,0,0,COLLEGE,1,0\n"
        ),
        "MasterEvents.csv": (
            "eventID,eventCategory,name,location,description,image,session1Timings,"
            "session2Timings,actualPrice,contentDocumentUrl,registrationLink,description2,"
            "eventDate,originalPrice,domain,locationLink,registrationStatus,scheduleDate,"
            "showCategory,showDays,coordinatorName,coordinatorPhone,coordinatorEmail,unexpectedExtraCol\n"
            "ws-ai-voice,WORKSHOPS,AI VOICE AGENTS,RJN/RMN,ASR lab mail bob@example.test,"
            "img.png,9:00 AM TO 12:00 PM,,649,doc.pdf,https://example.test/reg,Hands-on,"
            "\"January 6, 2027\",949,ARTIFICIAL INTELLIGENCE,https://maps.example.test,OPEN,,,"
            ",Bob Coord,9988776655,bob@example.test,extra\n"
        ),
        "labs.csv": (
            "id,labName,department,building,floor,room,startTime,startMeridiem,endTime,"
            "endMeridiem,startTime2,startMeridiem2,endTime2,endMeridiem2,capacity,gmapLink,"
            "description,image,createdAt,updatedAt,crowdLevel,crowdUpdatedAt,latitude,"
            "longitude,departmentWebsite,facultyCoordinator,contactNumber,unexpectedExtraCol\n"
            "uav-lab,UAV Lab,Aerospace,NAC-2,2,201,9:00,AM,12:00,PM,2:00,PM,5:00,PM,40,"
            "https://maps.example.test,Call 9000011111 for tour,lab.png,2026-12-01,2026-12-02,"
            "LOW,2026-12-02,12.9889,80.2286,https://ae.example.test,Dr Fake,9000011111,extra\n"
        ),
        "AccommodationGuest.csv": "id,name,phone\n1,Guest Fake,9000022222\n",
        "AccommodationStay.csv": "id,room\n1,A-101\n",
        "SocialCampaignRegistration.csv": "email,phone\nsoc@example.test,9000033333\n",
        "OrderSequence.csv": "seq\n42\n",
    }
    with zipfile.ZipFile(zip_path, "w") as zf:
        for name, content in files.items():
            zf.writestr(f"prod_data_export/{name}", content)


def test_strict_allowlist_strips_all_pii_and_quasi_identifiers(tmp_path: Path) -> None:
    zip_path = tmp_path / "synthetic_export.zip"
    out_dir = tmp_path / "anonymized"
    _write_raw_synthetic_zip(zip_path)

    reports = run_anonymization(zip_path, out_dir, SYNTH_SALT)
    report_map = {r.table_name: r for r in reports}

    # Unused operational & sequence tables skipped
    for skipped in (
        "AccommodationGuest.csv",
        "AccommodationStay.csv",
        "SocialCampaignRegistration.csv",
        "OrderSequence.csv",
    ):
        assert report_map[skipped].action == "skipped"
        assert not (out_dir / skipped).exists()

    # Every output CSV must contain ONLY allowlisted columns and NONE of the forbidden columns
    for table_name, allowed_cols in TABLE_ALLOWLIST.items():
        df = pd.read_csv(out_dir / table_name, dtype=str, keep_default_na=False)
        assert set(df.columns) <= set(allowed_cols), (
            f"Non-allowlisted columns found in {table_name}: {set(df.columns) - set(allowed_cols)}"
        )
        for col in FORBIDDEN_QUASI_ID_COLS:
            assert col not in df.columns, f"Forbidden column {col!r} leaked in {table_name}"

    # Verify zero raw PII / secret values anywhere in any output CSV
    forbidden_values = [
        "Alice Synth",
        "alice.synth@example.test",
        "Alice.Synth@Example.TEST",
        "bob@example.test",
        "extra@example.test",
        "other@example.test",
        "team@example.test",
        "9876543210",
        "9123456789",
        "9988776655",
        "9000011111",
        "12 Fake Street Chennai",
        "2004-05-10",
        "/uploads/aadhar_1.pdf",
        "/uploads/dis_1.pdf",
        "/uploads/id.png",
        "/docs/cert.pdf",
        "order_FAKE1",
        "pay_FAKE1",
        "pay_FAKE2",
        "sig_FAKE1",
        "SHAA-0001",
        "shaa-0001",
        "WRONG-UID-999",
        "IOH-RAW-77",
        "pass-raw-1",
        "Mr Principal",
        "Ms Teacher",
        "TN01AB1234",
        "gid-999",
        "gid-888",
        "Mandakini",
        "Tapti",
        "Godavari",
        "Cauvery",
        "surprise-val",
        "Bob Coord",
        "Dr Fake",
    ]
    for csv_file in out_dir.glob("*.csv"):
        text = csv_file.read_text(encoding="utf-8")
        for secret in forbidden_values:
            assert secret not in text, f"Leaked {secret!r} in {csv_file.name}"

    # Verify regex redaction operated on kept text columns (including catalog tables)
    ioh_df = pd.read_csv(out_dir / "IOHReg.csv", dtype=str, keep_default_na=False)
    assert "[REDACTED_EMAIL]" in ioh_df.loc[0, "departmentName"]
    assert "[REDACTED_PHONE]" in ioh_df.loc[0, "otherProfession"]
    assert "userId" not in ioh_df.columns
    assert ioh_df.loc[0, "isPersonWithDisability"] == "t"

    master_df = pd.read_csv(out_dir / "MasterEvents.csv", dtype=str, keep_default_na=False)
    assert "[REDACTED_EMAIL]" in master_df.loc[0, "description"]
    assert master_df.loc[0, "name"] == "AI VOICE AGENTS"

    labs_df = pd.read_csv(out_dir / "labs.csv", dtype=str, keep_default_na=False)
    assert "[REDACTED_PHONE]" in labs_df.loc[0, "description"]
    assert labs_df.loc[0, "labName"] == "UAV Lab"

    # Verify deterministic join keys remain intact across tables
    expected_email_hash = hmac_hash("alice.synth@example.test", SYNTH_SALT)
    expected_sid_hash = hmac_hash("SHAA-0001", SYNTH_SALT)

    user_df = pd.read_csv(out_dir / "User.csv", dtype=str, keep_default_na=False)
    wp_df = pd.read_csv(out_dir / "WorkshopPurchase.csv", dtype=str, keep_default_na=False)
    wpi_df = pd.read_csv(out_dir / "WorkshopPurchaseItem.csv", dtype=str, keep_default_na=False)
    unstop_df = pd.read_csv(out_dir / "UnstopRegistration.csv", dtype=str, keep_default_na=False)
    pass_df = pd.read_csv(out_dir / "Passport.csv", dtype=str, keep_default_na=False)
    acc_df = pd.read_csv(out_dir / "Accommodation.csv", dtype=str, keep_default_na=False)

    assert user_df.loc[0, "shaastra_id_hash"] == expected_sid_hash
    assert user_df.loc[0, "email_hash"] == expected_email_hash
    assert wp_df.loc[0, "shaastra_id_hash"] == expected_sid_hash
    assert pass_df.loc[0, "shaastra_id_hash"] == expected_sid_hash
    assert acc_df.loc[0, "shaastra_id_hash"] == expected_sid_hash
    assert acc_df.loc[0, "email_hash"] == expected_email_hash
    assert unstop_df.loc[0, "email_hash"] == expected_email_hash
    assert ioh_df.loc[0, "email_hash"] == expected_email_hash
    assert wp_df.loc[0, "purchase_id_hash"] == wpi_df.loc[0, "purchase_id_hash"]
    assert list(wpi_df.columns) == ["purchase_id_hash", "eventID"]
    assert list(unstop_df.columns) == ["email_hash", "eventID", "importedAt"]


def test_anonymize_directory_input(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "Passport.csv").write_text(
        "passportId,shaastraID,passportType,paid,paymentState,razorpayOrderId,hostel\n"
        "p-1,SHAA-123,GOLD,t,SUCCESS,order_SECRET,Tapti\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    run_anonymization(raw_dir, out_dir, SYNTH_SALT)
    df = pd.read_csv(out_dir / "Passport.csv", dtype=str, keep_default_na=False)
    assert set(df.columns) <= set(TABLE_ALLOWLIST["Passport.csv"])
    assert "passportId" not in df.columns
    assert "hostel" not in df.columns
    text = (out_dir / "Passport.csv").read_text(encoding="utf-8")
    assert "order_SECRET" not in text
    assert "SHAA-123" not in text
    assert hmac_hash("shaa-123", SYNTH_SALT) in text


@pytest.mark.parametrize(
    "bad_salt",
    [
        "",
        "   ",
        "change-me-locally",
        "pick-a-long-random-secret-here",
        "CHANGE-ME-LOCALLY",
    ],
)
def test_anonymize_refuses_empty_or_placeholder_salt(tmp_path: Path, bad_salt: str) -> None:
    with pytest.raises(ValueError, match="ANONYMIZE_SALT"):
        run_anonymization(tmp_path, tmp_path / "out", bad_salt)

    exit_code = main(["--input", str(tmp_path), "--output", str(tmp_path / "out"), "--salt", bad_salt])
    assert exit_code == 2
