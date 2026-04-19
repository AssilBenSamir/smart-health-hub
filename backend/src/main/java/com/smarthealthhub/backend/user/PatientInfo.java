package com.smarthealthhub.backend.PatientInfo;

import lombok.Data;
import java.time.LocalDateTime;
import java.util.List;

@Data
public class PatientInfo {
    private LocalDateTime dateOfBirth;
    private String bloodType;
    private List<String> allergies;
}