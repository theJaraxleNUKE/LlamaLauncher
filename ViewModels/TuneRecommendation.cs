using System;
using LlamaLauncher.Mvvm;
using LlamaLauncher.Services;

namespace LlamaLauncher.ViewModels;

/// <summary>One auto-tune card in Quick tune: a recommended layout, why, and llama.cpp's own check of it.</summary>
public sealed class TuneRecommendation : ObservableObject
{
    public TuneRecommendation(TuneCandidate candidate, Action<TuneRecommendation> apply, Action<TuneRecommendation> saveAsNew)
    {
        Candidate = candidate;
        ApplyCommand = new RelayCommand(_ => apply(this));
        SaveAsNewCommand = new RelayCommand(_ => saveAsNew(this));
        ToggleReasonsCommand = new RelayCommand(_ => ShowReasons = !ShowReasons);
    }

    public TuneCandidate Candidate { get; }

    public string Title => Candidate.Goal == TuneGoal.Balanced ? Candidate.Title + " (recommended)" : Candidate.Title;
    public string Headline => Candidate.Headline;
    public string Detail => Candidate.Detail;
    public string ReasonsText => Candidate.ReasonsText;

    public RelayCommand ApplyCommand { get; }
    public RelayCommand SaveAsNewCommand { get; }
    public RelayCommand ToggleReasonsCommand { get; }

    private bool _showReasons;
    public bool ShowReasons
    {
        get => _showReasons;
        set
        {
            if (SetProperty(ref _showReasons, value)) OnPropertyChanged(nameof(ReasonsButtonText));
        }
    }

    public string ReasonsButtonText => _showReasons ? "Hide why" : "Why";

    private string _checkText = string.Empty;
    /// <summary>llama.cpp's own projection for this layout, or why it couldn't be checked.</summary>
    public string CheckText
    {
        get => _checkText;
        private set
        {
            if (SetProperty(ref _checkText, value)) OnPropertyChanged(nameof(HasCheck));
        }
    }

    public bool HasCheck => _checkText.Length > 0;

    private bool _checkPassed;
    public bool CheckPassed { get => _checkPassed; private set => SetProperty(ref _checkPassed, value); }

    private bool _checkFailed;
    public bool CheckFailed { get => _checkFailed; private set => SetProperty(ref _checkFailed, value); }

    public FitCheck? Check { get; private set; }

    public void SetChecking() => SetCheck(null, "Checking with llama.cpp...");

    public void SetCheck(FitCheck? check, string? text = null)
    {
        Check = check;
        CheckPassed = check is { Fits: true };
        CheckFailed = check is { Ran: true, Fits: false };
        CheckText = text ?? check?.Message ?? string.Empty;
    }
}
