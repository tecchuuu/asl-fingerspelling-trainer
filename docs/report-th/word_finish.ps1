# Open the built .docx in Word, fill the contents page, save it, and export the PDF.
# Word does the PDF so Thai line breaking matches what Word shows.
# Same steps as the CS498 report's word_finish.ps1.
param([string]$In, [string]$Out, [string]$Pdf)
$ErrorActionPreference = "Stop"
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($In, $false, $false)
    # page numbers in the contents need the layout first
    $doc.Repaginate()
    foreach ($toc in $doc.TablesOfContents) { $toc.Update() }
    $doc.Fields.Update() | Out-Null
    $doc.SaveAs2($Out, 16)          # wdFormatDocumentDefault (.docx)
    $doc.ExportAsFixedFormat($Pdf, 17)   # wdExportFormatPDF
    "pages: " + $doc.ComputeStatistics(2)
    $doc.Close($false)
}
finally {
    $word.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}
